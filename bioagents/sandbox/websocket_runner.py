"""Bound Jupyter execution without mistaking socket silence for completion."""

from __future__ import annotations

import base64
import io
import json
import math

# Required by the upstream wire format; opcode checks and find_class reject objects.
import pickle  # nosec B403
import pickletools  # nosec B403
import time
import uuid
from queue import Empty, Full, Queue
from threading import Event, Thread

from smolagents.local_python_executor import CodeOutput
from smolagents.remote_executors import (
    AgentError,
    RemotePythonExecutor,
    _websocket_send_execute_request,
)
from websocket import WebSocketTimeoutException


class RemoteExecutionError(RuntimeError):
    """The execution transport or kernel failed, leaving its state uncertain."""


class _PrimitiveUnpickler(pickle.Unpickler):
    def find_class(self, _module, _name):
        raise pickle.UnpicklingError("Final answers cannot instantiate Python classes")


def _decode_final_answer(payload):
    """Keep the upstream wire format without executing pickle instructions on the host."""
    if not isinstance(payload, str) or len(payload) > 8 * 1024 * 1024:
        raise ValueError("Invalid or oversized final-answer payload")
    data = base64.b64decode(payload, validate=True)
    forbidden = {
        "GLOBAL",
        "STACK_GLOBAL",
        "REDUCE",
        "INST",
        "OBJ",
        "NEWOBJ",
        "NEWOBJ_EX",
        "EXT1",
        "EXT2",
        "EXT4",
    }
    if any(op.name in forbidden for op, _, _ in pickletools.genops(data)):
        raise pickle.UnpicklingError("Only plain Python values are allowed in final answers")
    return _PrimitiveUnpickler(io.BytesIO(data)).load()


def _append_sandbox_api_hints(detail: str, code: str = "") -> str:
    """Append concise deterministic hints for recurring hallucinated library APIs (#100)."""
    hints: list[str] = []
    if "GetMurckoScaffold" in detail:
        hints.append(
            "RDKit Murcko scaffold API: use "
            "`from rdkit.Chem.Scaffolds import MurckoScaffold; "
            "MurckoScaffold.GetScaffoldForMol(mol)`."
        )
    if "CalcSAScore" in detail or "No module named 'SCScore'" in detail or "SCScore" in detail:
        hints.append(
            "RDKit synthetic accessibility (SA) score lives in RDContrib: "
            "`import os, sys; from rdkit import RDConfig; "
            "sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score')); "
            "import sascorer; sascorer.calculateScore(mol)`."
        )
    if "has no attribute 'rdMolDescriptors'" in detail:
        hints.append("Import explicitly: `from rdkit.Chem import rdMolDescriptors`.")
    if "SyntaxError" in detail and (
        "unterminated string literal" in detail
        or (isinstance(code, str) and len(code.splitlines()) > 100 and "..." in code)
    ):
        hints.append(
            "Split large cells into smaller (<80-line) steps and never leave `...` "
            "placeholder elisions inside Python code."
        )
    if not hints:
        return detail
    return f"{detail}\n\n[API HINT]\n" + "\n".join(f"- {h}" for h in hints)


def execution_timeout_seconds() -> float:
    """Read a finite, positive per-execution budget (independent of agent steps).

    Same source of truth as the resilient executor, so a cell has one deadline.
    """
    from bioagents.sandbox.time_budget import cell_execution_timeout_sec

    return cell_execution_timeout_sec()


#: Grace period to wait for a missing ``execute_reply`` after a matching ``busy`` -> ``idle``
#: transition on IOPub before returning captured outputs instead of hanging until cell timeout.
_IDLE_GRACE_SEC = 5.0
#: Minimum cell timeout budget required to enable the idle-grace fallback (keeps fast tests strict).
_IDLE_GRACE_MIN_BUDGET_SEC = 10.0


def _send_execute_request_matching_session(code: str, ws) -> str:
    """Send execute_request with explicit shell channel and matching WebSocket session_id."""
    session_id = getattr(ws, "_bioagents_session_id", None)
    if not session_id:
        return str(_websocket_send_execute_request(code, ws))
    msg_id = str(uuid.uuid4())
    execute_request = {
        "channel": "shell",
        "header": {
            "msg_id": msg_id,
            "username": "anonymous",
            "session": str(session_id),
            "msg_type": "execute_request",
            "version": "5.0",
        },
        "parent_header": {},
        "metadata": {},
        "content": {
            "code": code,
            "silent": False,
            "store_history": True,
            "user_expressions": {},
            "allow_stdin": False,
        },
    }
    ws.send(json.dumps(execute_request))
    return msg_id


def run_code_over_websocket(code, ws, logger, *, timeout=None) -> CodeOutput:
    """Complete on a matching shell reply without waiting for IOPub idle.

    A dedicated reader keeps the monotonic deadline outside ``ws.recv()``:
    websocket-client can process control frames internally without returning.
    The caller must provide a fresh connection for each execution. The connection
    is aborted on exit to wake the reader; socket silence never means success.
    """
    budget = execution_timeout_seconds() if timeout is None else float(timeout)
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("Execution timeout must be finite and > 0")
    deadline = time.monotonic() + budget
    ws.settimeout(min(1.0, budget))
    messages: Queue[str | bytes | Exception] = Queue(maxsize=64)
    stopped = Event()
    reader = None
    outputs = []

    def publish(value):
        while not stopped.is_set():
            try:
                messages.put(value, timeout=0.1)
                return
            except Full:
                continue

    def receive():
        while not stopped.is_set():
            try:
                raw = ws.recv()
                if not raw:
                    raise RemoteExecutionError("Jupyter WebSocket disconnected")
                publish(raw)
            except (WebSocketTimeoutException, TimeoutError):
                continue
            except Exception as exc:
                publish(exc)
                return

    try:
        msg_id = _send_execute_request_matching_session(code, ws)
        reader = Thread(target=receive, name="bioagents-jupyter-reader", daemon=True)
        reader.start()
        result = None
        is_final_answer = False
        saw_reply = False
        saw_busy = False
        idle_since: float | None = None
        while not saw_reply:
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0:
                raise TimeoutError(
                    f"Jupyter execution exceeded {budget:g}s; completion was not confirmed"
                )
            wait_timeout = remaining
            if budget >= _IDLE_GRACE_MIN_BUDGET_SEC and saw_busy and idle_since is not None:
                grace_remaining = _IDLE_GRACE_SEC - (now - idle_since)
                if grace_remaining <= 0:
                    logger.log(
                        f"Jupyter kernel transitioned busy->idle for request {msg_id[:8]} "
                        f"but no execute_reply arrived within {_IDLE_GRACE_SEC:g}s; "
                        "completing with captured outputs."
                    )
                    break
                wait_timeout = min(remaining, grace_remaining)
            try:
                raw = messages.get(timeout=wait_timeout)
            except Empty as exc:
                if budget >= _IDLE_GRACE_MIN_BUDGET_SEC and saw_busy and idle_since is not None:
                    if (time.monotonic() - idle_since) >= (_IDLE_GRACE_SEC - 1e-3):
                        logger.log(
                            f"Jupyter kernel transitioned busy->idle for request {msg_id[:8]} "
                            f"but no execute_reply arrived within {_IDLE_GRACE_SEC:g}s; "
                            "completing with captured outputs."
                        )
                        break
                    continue
                raise TimeoutError(
                    f"Jupyter execution exceeded {budget:g}s; completion was not confirmed"
                ) from exc
            if isinstance(raw, Exception):
                raise RemoteExecutionError(f"Jupyter receive failed: {raw}") from raw
            try:
                msg = json.loads(raw)
                kind = msg.get("msg_type") or msg.get("header", {}).get("msg_type", "")
                content = msg.get("content", {})
                parent = msg.get("parent_header", {}).get("msg_id")
            except (ValueError, TypeError, AttributeError) as exc:
                raise RemoteExecutionError("Invalid Jupyter WebSocket message") from exc
            if not isinstance(content, dict):
                raise RemoteExecutionError("Invalid Jupyter message content")

            # Kernel lifecycle events affect the entire session, including events
            # that have no parent execution request. Parentless idle does not.
            if kind == "status" and content.get("execution_state") in ("dead", "restarting"):
                raise RemoteExecutionError(f"Kernel entered {content['execution_state']} state")
            if parent != msg_id:
                continue
            if kind == "status":
                exec_state = content.get("execution_state")
                if exec_state == "busy":
                    saw_busy = True
                    idle_since = None
                elif exec_state == "idle" and saw_busy:
                    idle_since = time.monotonic()
                continue
            if kind == "stream":
                text = content.get("text", "")
                if not isinstance(text, str):
                    raise RemoteExecutionError("Invalid Jupyter stream text")
                outputs.append(text)
            elif kind == "execute_result":
                data = content.get("data", {})
                if not isinstance(data, dict):
                    raise RemoteExecutionError("Invalid Jupyter result data")
                if not is_final_answer:
                    result = data.get("text/plain")
            elif kind in ("execute_reply", "error"):
                if kind == "execute_reply":
                    saw_reply = True
                status = content.get("status")
                if kind == "error" or status in ("error", "aborted"):
                    if content.get("ename") == RemotePythonExecutor.FINAL_ANSWER_EXCEPTION:
                        try:
                            result = _decode_final_answer(content["evalue"])
                        except Exception as exc:
                            raise AgentError(
                                "Invalid final-answer payload. Return plain Python values "
                                "(strings, numbers, lists, tuples or dictionaries); save custom objects to files.",
                                logger,
                            ) from exc
                        is_final_answer = True
                    else:
                        traceback = content.get("traceback", [])
                        if not isinstance(traceback, list) or not all(
                            isinstance(line, str) for line in traceback
                        ):
                            raise RemoteExecutionError("Invalid Jupyter error traceback")
                        detail = "\n".join(traceback)
                        base_err = detail or content.get("evalue") or "Kernel execution failed"
                        raise AgentError(
                            _append_sandbox_api_hints(base_err, code),
                            logger,
                        )
                elif kind == "execute_reply" and status != "ok":
                    raise RemoteExecutionError(f"Unexpected execute_reply status: {status!r}")
        return CodeOutput(output=result, logs="".join(outputs), is_final_answer=is_final_answer)
    except Exception as exc:
        # AgentError already logs itself in its constructor; avoid duplicate error echoes (issue #94).
        if not isinstance(exc, AgentError):
            logger.log_error(f"Code execution failed: {exc}")
        if outputs and not isinstance(exc, AgentError):
            logger.log_error("Captured execution output:\n" + "".join(outputs)[-4000:])
        raise
    finally:
        stopped.set()
        # abort() interrupts a blocked recv without a WebSocket close handshake.
        try:
            ws.abort()
        except Exception:
            logger.log_error("Could not abort the Jupyter WebSocket reader")
        if reader is not None:
            reader.join(timeout=1.0)
            if reader.is_alive():
                logger.log_error("Jupyter reader did not stop after socket abort")
