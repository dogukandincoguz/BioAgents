"""ML Agent for designing and executing traditional machine learning systems."""

import logging
import re
import time
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage
from smolagents import CodeAgent

from bioagents.llms.adapters import LangChainModelAdapter
from bioagents.llms.llm_provider import get_llm
from bioagents.prompts.prompt_loader import load_prompt
from bioagents.prompts.tool_context import apply_tool_context
from bioagents.sandbox.coder_executor import create_executor
from bioagents.sandbox.coder_helpers import (
    DEFAULT_ML_IMPORTS,
    append_code_agent_status_footer,
    append_completion_marker,
    build_partial_result,
    build_task_with_output_dir,
    collect_code_agent_run_telemetry,
    extract_available_data,
    extract_current_instruction,
    extract_original_query,
    format_coder_result,
    infer_output_dir,
    persist_handoff_context,
)
from bioagents.sandbox.time_budget import set_recovery_roots
from bioagents.tools.selected_runtime import bind_agent_node, code_agent_tools

logger = logging.getLogger("BioAgents")

ML_AGENT_PROMPT = load_prompt("ml_agent")


def create_ml_agent(
    tools: list | None = None,
    additional_imports: list[str] | None = None,
    max_steps: int = 20,
) -> CodeAgent:
    """
    Create the ML Agent instance.

    Args:
        tools: List of tools available to the agent
        additional_imports: Additional Python packages to allow in the sandbox
        max_steps: Maximum number of execution steps

    Returns:
        A CodeAgent instance that can generate and execute Python code via Jupyter notebooks
    """
    tools = code_agent_tools(tools)

    if additional_imports is None:
        additional_imports = DEFAULT_ML_IMPORTS

    lc_model = get_llm(prompt_name="ml_agent")
    model = LangChainModelAdapter(lc_model)
    executor = create_executor("ml", additional_imports)

    # Escape Jinja2 template syntax in instructions to avoid conflicts
    escaped_instructions = apply_tool_context(load_prompt("ml_agent"))

    from bioagents.sandbox.coder_helpers import PermissiveList

    agent = CodeAgent(
        tools=tools,
        model=model,
        executor=executor,
        additional_authorized_imports=PermissiveList(additional_imports),
        max_steps=max_steps,
        instructions=escaped_instructions,
        code_block_tags="markdown",
    )

    return agent


def _delivered_final_answer(agent: Any) -> bool:
    meta = getattr(agent, "_last_execution_meta", None)
    if isinstance(meta, dict):
        return bool(meta.get("delivered_final_answer"))
    agent_memory = getattr(agent, "memory", None)
    steps = getattr(agent_memory, "steps", None)
    if isinstance(steps, list):
        return any(getattr(step, "is_final_answer", False) for step in steps)
    return False


def _subagent_step_kwargs(agent: Any) -> dict[str, Any]:
    """Internal smolagents steps, attached to the message so run logs can persist them."""
    from bioagents.sandbox.coder_helpers import (
        SUBAGENT_STEPS_KEY,
        serialize_code_agent_steps,
        summarize_code_agent_steps,
    )

    steps = serialize_code_agent_steps(agent)
    return {SUBAGENT_STEPS_KEY: steps, "subagent_summary": summarize_code_agent_steps(steps)}


def create_ml_node(agent: CodeAgent) -> Callable:
    """
    Create the ML Agent node function.

    Args:
        agent: The CodeAgent instance to wrap

    Returns:
        A function that can be used as a LangGraph node
    """

    def ml_node(state: dict[str, Any]) -> dict[str, Any]:
        """Memory-based ML node.

        Writes structured results into shared memory via the agent wrapper.
        Returns a dict: {data, raw_output, tool_calls, error}
        """
        messages = state.get("messages", [])

        original_query = extract_original_query(messages)
        available_data = extract_available_data(messages)
        output_dir = state.get("output_dir")
        artifact_dir = infer_output_dir(output_dir, original_query)
        set_recovery_roots([artifact_dir, output_dir])

        task = build_task_with_output_dir(
            original_query,
            available_data,
            output_dir,
            current_instruction=extract_current_instruction(messages),
            handoff_context_path=persist_handoff_context(messages),
        )
        started_at = time.time()

        try:
            logger.info("Starting ML agent execution")
            result = agent.run(task)
            delivered = _delivered_final_answer(agent)
            telemetry = collect_code_agent_run_telemetry(agent)
            content = format_coder_result(result, delivered_final_answer=delivered)
            if not delivered:
                partial = build_partial_result(
                    agent,
                    "the ML agent stopped without calling final_answer",
                    artifact_dir,
                    started_at,
                )
                if partial:
                    content = f"{partial}\n\n{content}"
            content = append_code_agent_status_footer(content, telemetry)

            execution_steps: list[dict[str, Any]] = []

            # Guard against union type: agent.memory may not have .steps
            agent_memory = getattr(agent, "memory", None)
            raw_steps = getattr(agent_memory, "steps", []) if agent_memory is not None else []

            for step in raw_steps:
                if hasattr(step, "task"):
                    continue

                step_data: dict[str, Any] = {"step": len(execution_steps) + 1}

                if hasattr(step, "thought") and step.thought:
                    step_data["thought"] = step.thought
                elif hasattr(step, "model_output") and step.model_output:
                    thought = step.model_output
                    thought = re.sub(r"```python\n[\s\S]*?```", "", thought).strip()
                    if thought:
                        step_data["thought"] = thought

                if hasattr(step, "code") and step.code:
                    step_data["code"] = step.code
                elif hasattr(step, "model_output") and step.model_output:
                    code_match = re.search(r"```python\n([\s\S]*?)```", step.model_output)
                    if code_match:
                        step_data["code"] = code_match.group(1)

                if hasattr(step, "observations") and step.observations:
                    step_data["output"] = str(step.observations)

                if hasattr(step, "logs") and step.logs:
                    step_data["logs"] = step.logs

                if any(k in step_data for k in ["thought", "code", "output", "logs"]):
                    execution_steps.append(step_data)

            logger.info("Extracted %d execution steps", len(execution_steps))

            if (
                delivered
                and not content.startswith("Error in ")
                and not telemetry.get("max_steps_reached")
            ):
                content = append_completion_marker(content)

            structured = {
                "model_result": {
                    "summary": content,
                    "code_steps": execution_steps,
                }
            }

            return {
                "data": structured,
                "raw_output": content,
                "tool_calls": [],
                "error": None,
                "messages": [
                    AIMessage(
                        content=content,
                        name="ML",
                        additional_kwargs=_subagent_step_kwargs(agent),
                    )
                ],
            }

        except Exception as e:
            import traceback

            error_msg = f"Error executing ML code: {e}\n\nTraceback:\n{traceback.format_exc()}"
            logger.error("ML agent error: %s", error_msg)
            return {
                "data": {},
                "raw_output": "",
                "tool_calls": [],
                "error": error_msg,
                "messages": [
                    AIMessage(
                        content=error_msg,
                        name="ML",
                        additional_kwargs=_subagent_step_kwargs(agent),
                    )
                ],
            }

    return bind_agent_node(ml_node)
