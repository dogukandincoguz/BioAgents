"""Shared helper functions for agent modules."""

import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


def resolve_tool_name(tool: Any) -> str:
    """Return a stable tool name for dict registration (handles unittest.mock.Mock)."""
    if isinstance(tool, BaseTool):
        return str(tool.name)
    mock_name = getattr(tool, "_mock_name", None)
    if isinstance(mock_name, str) and mock_name:
        return mock_name
    n = getattr(tool, "name", None)
    if isinstance(n, str) and n:
        return n
    if callable(tool):
        fn = getattr(tool, "__name__", None)
        if isinstance(fn, str) and fn:
            return fn
    return str(tool)


# Conduct rules injected into every tool-using agent; these failure modes span all agents.
AGENT_CONDUCT_RULES = """[AGENT CONDUCT RULES — these override any conflicting instruction]

1. EVIDENCE. Only report values that a tool actually returned in this conversation. If a
   number, sequence, structure, score or file does not appear in a tool result, it does
   not exist. Never estimate, approximate, or supply a "typical" value in its place.
   Outputs, metrics, and files produced by sandbox code-execution agents (Coder, ML, DL — marked with [CODER_STATUS: completed] or listed in [WORKSPACE ARTIFACTS]) ARE verified tool/execution outputs. Never retract or dismiss results produced by Coder, ML, or DL agents simply because they ran in the Python sandbox rather than via a LangChain ToolMessage.

2. TOOL ERRORS ARE NOT RESULTS. A tool result containing "status": "error",
   "capability_unavailable", "not_implemented", or "performed_any_computation": false
   means NOTHING was computed. Report the failure and the named missing capability. Never
   describe the intended output as if it had been produced.

3. STAY IN SCOPE. Do only the task you were given, with the tools you were given. You
   cannot do work that requires tools you do not have. If the task needs a capability you
   lack, stop and report precisely what is missing and what you did accomplish — handing
   back is a successful outcome, not a failure.
   Only call tools that are bound to your agent. Do NOT attempt tasks outside your specialist scope (e.g., Analysis must not attempt docking or database fetching; Literature must only search literature). When the next step requires another capability—such as molecular docking ('docking' agent), BLAST alignment ('genomics' agent), plotting ('visualization' agent), or custom Python/RDKit/pandas computation and file generation ('coder', 'ml', or 'dl' sandbox agents)—report your completed findings clearly and instruct the Supervisor which specialist or sandbox agent to call next.

4. DO NOT SIMULATE. Never mock, stub, fake or hard-code a result to make a workflow
   appear to complete, and never substitute random values for a real computation.

5. SPEAK ONLY FOR YOURSELF. Describe what YOU did. Do not state or imply that another
   agent performed work; you cannot see their execution, only their messages. Equally,
   never assert that "no results exist" or "no files were produced" globally simply
   because your own turn had no tool calls — check [VERIFIED SANDBOX EXECUTION] tags
   and [WORKSPACE ARTIFACTS] first.

6. REPEATED FAILURE. If the same approach fails twice, stop and report it. Do not keep
   retrying variations — hand back so the supervisor can re-route."""


def _conduct_message_content() -> str:
    """Build the conduct rules plus the shared-workspace note for this run.

    The workspace note is resolved per call because the sandbox directory depends on the
    active workspace. Agents cannot reuse each other's output files unless they are told
    where those files land and in what form paths are exchanged.
    """
    try:
        from bioagents.sandbox.workspace import describe_shared_workspace, workspace_root

        return f"{AGENT_CONDUCT_RULES}\n\n{describe_shared_workspace(workspace_root())}"
    except Exception:  # pragma: no cover - the rules must survive a sandbox failure
        logger.debug("Could not describe shared workspace; sending conduct rules only.")
        return AGENT_CONDUCT_RULES


MAX_RETRIES = 2

MAX_TOOL_RESULT_LENGTH = 12000
MAX_AI_CONTENT_LENGTH = 8000
MAX_CONTEXT_MESSAGES = 30


def get_content_text(content) -> str:
    """Extract text from various content formats.

    Args:
        content: Content that can be a string, list of blocks, or other format

    Returns:
        Extracted text as a string
    """
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        # Handle list of content blocks (e.g., [{"type": "text", "text": "..."}])
        text_parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif isinstance(block, str):
                text_parts.append(block)
        return " ".join(text_parts)
    return str(content) if content else ""


def is_empty_response(response) -> bool:
    """Check if an LLM response is effectively empty.

    Args:
        response: The LLM response message

    Returns:
        True if the response has no content and no tool calls
    """
    has_content = bool(get_content_text(response.content).strip())
    has_tool_calls = hasattr(response, "tool_calls") and bool(response.tool_calls)
    return not has_content and not has_tool_calls


def get_message_content(msg) -> str:
    """Extract text content from a message, handling various formats.

    Args:
        msg: A message object or dict

    Returns:
        The text content of the message
    """
    if hasattr(msg, "content"):
        content = msg.content
        if isinstance(content, str):
            return content
        elif isinstance(content, list):
            # Handle list of content blocks (e.g., [{"type": "text", "text": "..."}])
            text_parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    text_parts.append(block)
            return " ".join(text_parts)
        return str(content)
    elif isinstance(msg, dict):
        return str(msg.get("content", ""))
    return ""


def extract_task_from_messages(messages) -> str:
    """Try to extract the main task from recent messages.

    Args:
        messages: List of conversation messages

    Returns:
        A hint string describing the detected task
    """
    for msg in reversed(messages[-5:]):
        content = get_content_text(getattr(msg, "content", ""))

        uniprot_match = re.search(r"\b([A-Z][A-Z0-9]{5}|[A-Z]\d{5})\b", content)
        if uniprot_match:
            return f"fetch_uniprot_fasta for protein ID: {uniprot_match.group(1)}"

        if "fasta" in content.lower() or "sequence" in content.lower():
            return "fetch protein sequence using fetch_uniprot_fasta tool"

        if "search" in content.lower() or "find" in content.lower():
            return "search using tool_universe_find_tools and tool_universe_call_tool"

    return "complete the research task using available tools"


def create_retry_response(
    agent_name: str,
    messages_with_system: list,
    tool_names: list[str],
    llm_with_tools,
    task_extractor=None,
) -> dict:
    """Handle retry logic for empty LLM responses.

    Args:
        agent_name: Name of the agent for logging
        messages_with_system: Messages including system prompt
        tool_names: List of available tool names
        llm_with_tools: LLM instance with tools bound
        task_extractor: Optional function to extract task hint from messages

    Returns:
        Dict with 'messages' key containing the response
    """
    from bioagents.prompts.tool_context import selected_system_messages

    messages_with_system = selected_system_messages(messages_with_system, agent_name=agent_name)
    for attempt in range(MAX_RETRIES + 1):
        logger.info(
            "Invoking LLM for %s (attempt %d/%d)",
            agent_name,
            attempt + 1,
            MAX_RETRIES + 1,
        )
        try:
            response = llm_with_tools.invoke(messages_with_system)
        except TimeoutError as exc:
            logger.warning("%s LLM invoke timed out: %s", agent_name, exc)
            return {
                "messages": [
                    AIMessage(
                        content=(
                            f"[TIMEOUT] Agent '{agent_name}' could not complete: {exc}. "
                            "Preserving prior results without issuing another blocking retry."
                        )
                    )
                ]
            }

        if not is_empty_response(response):
            return {"messages": [response]}

        if attempt < MAX_RETRIES:
            logger.warning(
                f"{agent_name} received empty response from LLM "
                f"(attempt {attempt + 1}/{MAX_RETRIES + 1}). Retrying..."
            )
            if tool_names:
                if task_extractor:
                    original_messages = messages_with_system[1:]
                    task_hint = task_extractor(original_messages)
                    hint_content = (
                        f"Your previous response was empty. Please use your tools to {task_hint}. "
                        f"Available tools: {', '.join(tool_names)}"
                    )
                else:
                    hint_content = (
                        f"Your previous response was empty. Please analyze the data or use your tools. "
                        f"Available tools: {', '.join(tool_names)}"
                    )
            else:
                hint_content = (
                    "Your previous response was empty. You MUST provide a substantive text "
                    "response synthesizing the information available in the conversation."
                )
            hint_message = SystemMessage(content=hint_content)
            messages_with_system.append(hint_message)
        else:
            logger.error(
                f"{agent_name} received {MAX_RETRIES + 1} consecutive empty responses. "
                "Returning error message."
            )

    if task_extractor:
        original_messages = messages_with_system[1:]
        task_hint = task_extractor(original_messages)
        error_content = (
            f"I apologize, but I was unable to process this request. "
            f"The task appears to be: {task_hint}. "
            f"Available tools: {', '.join(tool_names)}. "
            f"Please try rephrasing your request or check if there are any configuration issues."
        )
    else:
        error_content = (
            "I apologize, but I was unable to process this analysis request. "
            f"Available tools: {', '.join(tool_names)}. "
            "Please try rephrasing your request or provide more specific data to analyze."
        )

    error_response = AIMessage(content=error_content)
    return {"messages": [error_response]}


def _strip_signature_blobs(content):
    """Strip base64 signature blobs and other non-essential metadata from content."""
    if isinstance(content, str):
        return re.sub(
            r"'extras':\s*\{[^}]*'signature':\s*'[A-Za-z0-9+/=]{100,}'[^}]*\}",
            "'extras': {<signature stripped>}",
            content,
        )
    if isinstance(content, list):
        cleaned = []
        for block in content:
            if isinstance(block, dict):
                block = dict(block)
                if block.get("extras") and isinstance(block["extras"], dict):
                    sig = block["extras"].get("signature", "")
                    if isinstance(sig, str) and len(sig) > 100:
                        block["extras"] = {"signature": "<stripped>"}
                if block.get("type") == "text":
                    text = block.get("text", "")
                    block["text"] = _strip_signature_blobs(text)
                cleaned.append(block)
            elif isinstance(block, str):
                cleaned.append(_strip_signature_blobs(block))
            else:
                cleaned.append(block)
        return cleaned
    return content


def _truncate_content(content, max_length: int) -> str:
    """Truncate content to max_length, preserving structure."""
    text = get_content_text(content)
    if len(text) <= max_length:
        return text
    return text[:max_length] + "\n... [truncated]"


def _sandbox_evidence_tag(msg: BaseMessage) -> str:
    """Summarize verified sandbox execution metadata attached to a code-agent message (issue #89)."""
    kwargs = getattr(msg, "additional_kwargs", None)
    if not isinstance(kwargs, dict):
        return ""
    summary = kwargs.get("subagent_summary")
    if not isinstance(summary, dict) or "step_count" not in summary:
        return ""
    steps = summary.get("step_count", 0)
    errors = summary.get("error_count", 0)
    delivered = bool(summary.get("delivered_final_answer", False))
    return (
        f"[VERIFIED SANDBOX EXECUTION: steps={steps}, errors={errors}, "
        f"delivered_final_answer={delivered}]"
    )


def _workspace_artifacts_system_message() -> SystemMessage | None:
    """Return a compact workspace artifact inventory so handoff agents see on-disk files (issue #89)."""
    try:
        from bioagents.agents.supervisor_helpers import describe_workspace_artifacts

        artifacts = describe_workspace_artifacts()
        if artifacts:
            return SystemMessage(
                content=(
                    "[WORKSPACE ARTIFACTS — VERIFIED ON DISK]\n"
                    f"{artifacts}\n"
                    "These files exist on disk in the shared workspace. Do not claim no files "
                    "or results were produced when artifacts are listed above."
                )
            )
    except Exception:  # pragma: no cover - never block agent invocation on workspace scan
        logger.debug("Could not attach workspace artifacts to handoff context.")
    return None


def prepare_messages_for_agent(
    messages: list,
    agent_name: str = "agent",  # noqa: ARG001
    max_messages: int = MAX_CONTEXT_MESSAGES,
    max_tool_result_len: int = MAX_TOOL_RESULT_LENGTH,
    max_ai_content_len: int = MAX_AI_CONTENT_LENGTH,
    summary_mode: bool = False,
    system_prompt: str | None = None,
) -> list:
    """Prepare messages for an agent by windowing and truncating.

    Keeps the original user query, supervisor handoff messages, and recent
    context while truncating large tool results and AI content blobs.

    Args:
        messages: Full message list from state
        agent_name: Name of the target agent (for logging)
        max_messages: Maximum number of messages to keep
        max_tool_result_len: Max chars for tool result content
        max_ai_content_len: Max chars for AI message content
        summary_mode: If True, keep only final agent outputs (for report/summary)
        system_prompt: Optional system prompt to prepend

    Returns:
        Windowed and truncated message list
    """
    if not messages:
        if system_prompt is not None:
            conduct = SystemMessage(content=_conduct_message_content())
            return [SystemMessage(content=system_prompt), conduct]
        return messages

    conduct = SystemMessage(content=_conduct_message_content())
    artifacts_msg = _workspace_artifacts_system_message()

    first_human = None
    supervisor_tasks = []
    recent: list[BaseMessage] = []  # noqa: F841

    for msg in messages:
        if isinstance(msg, HumanMessage) and first_human is None:
            first_human = msg
        if isinstance(msg, HumanMessage) and "[SUPERVISOR TASK]" in get_message_content(msg):
            supervisor_tasks.append(msg)

    if summary_mode:
        kept: list[BaseMessage] = []
        if first_human:
            kept.append(first_human)
        for msg in messages:
            if isinstance(msg, AIMessage):
                content = get_message_content(msg)
                if content.strip() and len(content.strip()) > 50:
                    name = getattr(msg, "name", "")
                    has_tool_calls = hasattr(msg, "tool_calls") and msg.tool_calls
                    if not has_tool_calls and name not in ("Supervisor",):
                        cleaned_content = _strip_signature_blobs(content)
                        truncated = _truncate_content(cleaned_content, max_ai_content_len)
                        evidence = _sandbox_evidence_tag(msg)
                        if evidence and evidence not in truncated:
                            truncated = f"{evidence}\n{truncated}"
                        if name and not truncated.startswith(f"[{name}"):
                            truncated = f"[{name} Agent]:\n{truncated}"
                        extra_kwargs = (
                            dict(msg.additional_kwargs)
                            if isinstance(getattr(msg, "additional_kwargs", None), dict)
                            else {}
                        )
                        kept.append(
                            AIMessage(
                                content=truncated,
                                name=name,
                                additional_kwargs=extra_kwargs,
                            )
                        )
            elif isinstance(msg, SystemMessage):
                content = get_message_content(msg)
                if "[SYSTEM]" in content or "[EXECUTION_SUCCESS]" in content:
                    kept.append(msg)
        for task_msg in supervisor_tasks:
            if task_msg not in kept:
                kept.append(task_msg)
        out: list[BaseMessage] = [conduct]
        if artifacts_msg is not None:
            out.append(artifacts_msg)
        out.extend(kept[-max_messages:])
        if system_prompt is not None:
            out.insert(0, SystemMessage(content=system_prompt))
        return out

    window_start = max(0, len(messages) - max_messages)
    windowed = messages[window_start:]

    if first_human and first_human not in windowed:
        windowed = [first_human, *windowed]

    # Preserve the session catalog SystemMessage so follow-ups can reference earlier work.
    session_context_msg = None
    for msg in messages:
        if isinstance(msg, SystemMessage):
            content = get_message_content(msg)
            if "[PREVIOUS SESSION CATALOG]" in content:
                session_context_msg = msg
                break
    if session_context_msg and session_context_msg not in windowed:
        windowed.insert(0, session_context_msg)

    for task_msg in supervisor_tasks:
        if task_msg not in windowed:
            windowed.insert(1 if first_human else 0, task_msg)

    result: list[BaseMessage] = []
    for msg in windowed:
        if isinstance(msg, ToolMessage):
            content = get_message_content(msg)
            if len(content) > max_tool_result_len:
                truncated = content[:max_tool_result_len] + "\n... [truncated]"
                result.append(
                    ToolMessage(
                        content=truncated,
                        tool_call_id=getattr(msg, "tool_call_id", ""),
                        name=getattr(msg, "name", ""),
                    )
                )
            else:
                result.append(msg)
        elif isinstance(msg, AIMessage):
            ai_content = msg.content
            cleaned = _strip_signature_blobs(ai_content)
            text = get_content_text(cleaned)
            has_tool_calls = hasattr(msg, "tool_calls") and msg.tool_calls
            msg_name = getattr(msg, "name", None)

            if len(text) > max_ai_content_len and not has_tool_calls:
                final_content = text[:max_ai_content_len] + "\n... [truncated]"
            elif isinstance(cleaned, str):
                final_content = cleaned
            else:
                final_content = text

            evidence = _sandbox_evidence_tag(msg)
            if evidence and isinstance(final_content, str) and evidence not in final_content:
                final_content = f"{evidence}\n{final_content}"

            if (
                msg_name
                and isinstance(final_content, str)
                and final_content.strip()
                and not final_content.startswith(f"[{msg_name}")
            ):
                final_content = f"[{msg_name} Agent]:\n{final_content}"

            extra_kwargs = (
                dict(msg.additional_kwargs)
                if isinstance(getattr(msg, "additional_kwargs", None), dict)
                else {}
            )
            new_msg = AIMessage(
                content=final_content,
                name=msg_name or "",
                additional_kwargs=extra_kwargs,
            )
            if has_tool_calls:
                new_msg.tool_calls = msg.tool_calls
            result.append(new_msg)
        else:
            result.append(msg)

    if artifacts_msg is not None:
        result.append(artifacts_msg)

    # Conduct rules go last: the most recent instruction is the most reliably followed.
    result.append(conduct)

    if system_prompt is not None:
        result.insert(0, SystemMessage(content=system_prompt))

    return result


def invoke_with_retry(
    agent_name: str,
    llm,
    messages_with_system: list,
    max_retries: int = MAX_RETRIES,
) -> dict:
    """Invoke an LLM with retry logic for empty responses.

    Works for agents that do NOT use tool binding (report, summary, critic).

    Args:
        agent_name: Name of the agent for logging
        llm: The LLM instance (without tools)
        messages_with_system: Messages including system prompt
        max_retries: Maximum retry attempts

    Returns:
        Dict with 'messages' key containing the response
    """
    from bioagents.prompts.tool_context import selected_system_messages

    messages_with_system = selected_system_messages(messages_with_system, agent_name=agent_name)
    timed_out_err: TimeoutError | None = None
    for attempt in range(max_retries + 1):
        try:
            response = llm.invoke(messages_with_system)
        except TimeoutError as exc:
            logger.warning("%s LLM invoke timed out: %s", agent_name, exc)
            timed_out_err = exc
            break

        if not is_empty_response(response):
            return {"messages": [response]}

        if attempt < max_retries:
            logger.warning(
                f"{agent_name} received empty response from LLM "
                f"(attempt {attempt + 1}/{max_retries + 1}). Retrying..."
            )
            hint = SystemMessage(
                content=(
                    "Your previous response was empty. You MUST provide a substantive response. "
                    "Analyze the conversation history and provide your analysis, findings, or summary."
                )
            )
            messages_with_system.append(hint)
        else:
            logger.error(f"{agent_name} received {max_retries + 1} consecutive empty responses.")

    best = extract_best_content(messages_with_system)
    if best:
        reason_label = f"{agent_name} timeout" if timed_out_err else f"{agent_name} failure"
        fallback = (
            f"[Auto-generated summary due to {reason_label}]\n\n"
            f"The following content was produced during this workflow:\n\n{best}"
        )
    elif timed_out_err:
        fallback = f"[TIMEOUT] Agent '{agent_name}' could not complete: {timed_out_err}."
    else:
        fallback = (
            f"I was unable to generate a response for this request. "
            f"The {agent_name} agent encountered repeated empty responses. "
            f"Please try again or rephrase the request."
        )

    return {"messages": [AIMessage(content=fallback)]}


def extract_best_content(messages: list) -> str:
    """Extract the most substantive content from message history.

    Scans all AIMessages for the longest, most meaningful content
    to use as a fallback when agents fail.

    Args:
        messages: Full message list

    Returns:
        The best content string, or empty string if nothing found
    """
    best_content = ""
    best_length = 0

    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        content = get_message_content(msg)
        content = _strip_signature_blobs(content) if isinstance(content, str) else content
        text = get_content_text(content) if not isinstance(content, str) else content
        text = text.strip()

        if not text:
            continue
        has_tool_calls = hasattr(msg, "tool_calls") and msg.tool_calls
        if has_tool_calls and not text:
            continue

        if len(text) > best_length:
            best_content = text
            best_length = len(text)

    if len(best_content) > 4000:
        best_content = best_content[:4000] + "\n... [truncated]"

    return best_content
