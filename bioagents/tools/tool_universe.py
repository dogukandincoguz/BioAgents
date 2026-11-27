"""Wrappers that expose the ToolUniverse catalog and SDK as LangChain tools."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import ClassVar

    from bioagents.tools.tool_selection import ToolSelection

import importlib
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

try:
    from langchain_core.tools import tool
except ModuleNotFoundError as exc:
    if exc.name != "langchain_core" and not (exc.name or "").startswith("langchain_core."):
        raise
    raise ModuleNotFoundError(
        "ToolUniverse LangChain wrappers require langchain-core; install the project dependencies",
        name=exc.name,
    ) from exc

from bioagents.limits import BLAST_CELL_BUDGET_SEC, BLAST_TIMEOUT_SEC
from bioagents.tools.tool_discovery import (
    METADATA_MISMATCH_NOTE,
    SOURCE_CATALOG,
    SOURCE_SDK,
    annotate_entry,
    get_local_tool,
    merge_ranked,
    search_local_tools,
)
from bioagents.tools.tool_policy import ToolPolicy, get_default_policy

logger = logging.getLogger(__name__)

# Most tools are HTTP lookups; this stops a hung one from holding an agent.
_DEFAULT_TOOL_BUDGET_SEC = 30.0

# Long-running tools, matched against the lowercased name; longest match wins. At the
# default 30 s these reported a timeout as a service failure.
_TOOL_BUDGETS_SEC: tuple[tuple[str, float], ...] = (
    ("vina", 1800.0),
    ("dock", 1800.0),
    ("chembl", 300.0),
    ("genmol", 60.0),
)

_LONG_RUNNING_TOOL_MARKERS = ("blast",)

# Tools served by a local implementation instead: ToolUniverse's BLAST uses qblast,
# which polls indefinitely and has no rate-limit backoff.
_OVERRIDDEN_TOOLS: dict[str, tuple[str, str]] = {
    "BLAST_protein_search": ("bioagents.tools.genomics_tools", "blast_protein_search_compat"),
    "BLAST_nucleotide_search": ("bioagents.tools.genomics_tools", "blast_protein_search_compat"),
}


_SINGLE_ATOM_SMILES_RE = re.compile(r"^\[?[A-Z][a-z]?(?:[+-]\d*|\d*[+-])?\]?$")
_ENUM_MISMATCH_RE = re.compile(r"'([^']+)' is not one of \[([^\]]+)\]")


def _is_degenerate_smiles(smiles: str) -> bool:
    """Return True for empty strings, bare atoms/inorganic ions, or <2-heavy-atom fragments (#98)."""
    s = (smiles or "").strip()
    if not s or _SINGLE_ATOM_SMILES_RE.fullmatch(s):
        return True
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(s)
        if mol is None or mol.GetNumHeavyAtoms() < 2:
            return True
    except ImportError:
        # Lightweight fallback when RDKit is not installed in the host process.
        letters = re.findall(r"[A-Za-z]", s)
        if len(letters) < 2:
            return True
    return False


def _extract_smiles_from_entry(entry: Any) -> str | None:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        for key in ("smiles", "SMILES", "molecule", "canonical_smiles"):
            val = entry.get(key)
            if isinstance(val, str):
                return val
    return None


def _postprocess_genmol_result(result: Any) -> Any:
    """Filter degenerate atoms/ions, dedupe SMILES, and flag mode collapse for genmol (#98)."""
    if not isinstance(result, dict):
        return result

    target_container = result
    list_key: str | None = None
    for candidate_container in (
        result,
        result.get("data") if isinstance(result.get("data"), dict) else None,
    ):
        if not isinstance(candidate_container, dict):
            continue
        for key in ("molecules", "smiles", "generated_molecules"):
            if isinstance(candidate_container.get(key), list):
                target_container = candidate_container
                list_key = key
                break
        if list_key is not None:
            break

    if list_key is None:
        return result

    raw_items: list[Any] = target_container[list_key]
    total_returned = len(raw_items)
    seen: set[str] = set()
    valid_unique: list[Any] = []
    degenerate_count = 0
    duplicate_count = 0

    for item in raw_items:
        smi = _extract_smiles_from_entry(item)
        if smi is None:
            valid_unique.append(item)
            continue
        if _is_degenerate_smiles(smi):
            degenerate_count += 1
            continue
        if smi in seen:
            duplicate_count += 1
            continue
        seen.add(smi)
        valid_unique.append(item)

    target_container[list_key] = valid_unique
    unique_valid_count = len(valid_unique)
    summary: dict[str, Any] = {
        "total_returned": total_returned,
        "unique_valid_count": unique_valid_count,
        "degenerate_filtered_count": degenerate_count,
        "duplicate_count": duplicate_count,
    }
    if total_returned >= 20 and (
        unique_valid_count < 5 or (unique_valid_count / total_returned) <= 0.10
    ):
        summary["mode_collapse_warning"] = (
            f"Severe mode collapse detected ({unique_valid_count} unique valid molecules out of "
            f"{total_returned} returned; {degenerate_count} degenerate single-atom/ion fragments "
            "filtered). Broaden the mask/temperature or switch generation strategy rather than "
            "repeating the same call in a loop."
        )
    result["genmol_quality_summary"] = summary
    return result


def _normalize_schema_enum_args(
    arguments: dict[str, Any], schema: dict[str, Any] | None
) -> dict[str, Any]:
    """Case-insensitively align string arguments with JSON-schema enum values (#100)."""
    if not isinstance(arguments, dict) or not isinstance(schema, dict):
        return arguments
    props = schema.get("properties")
    if not isinstance(props, dict):
        return arguments
    updated = dict(arguments)
    for key, val in arguments.items():
        if not isinstance(val, str):
            continue
        prop = props.get(key)
        if not isinstance(prop, dict):
            continue
        enum_vals = prop.get("enum")
        if not isinstance(enum_vals, list) or val in enum_vals:
            continue
        val_lower = val.lower()
        for allowed in enum_vals:
            if isinstance(allowed, str) and allowed.lower() == val_lower:
                updated[key] = allowed
                break
    return updated


def _fix_enum_arg_from_error(arguments: dict[str, Any], error_text: str) -> dict[str, Any] | None:
    """If an error reports `'val' is not one of [...]`, return case-corrected arguments (#100)."""
    match = _ENUM_MISMATCH_RE.search(error_text or "")
    if not match:
        return None
    bad_val = match.group(1)
    allowed_raw = match.group(2)
    allowed = [tok.strip().strip("'\"") for tok in allowed_raw.split(",") if tok.strip()]
    replacement = next((a for a in allowed if a.lower() == bad_val.lower()), None)
    if replacement is None or replacement == bad_val:
        return None
    updated = dict(arguments)
    changed = False
    for key, val in arguments.items():
        if isinstance(val, str) and val == bad_val:
            updated[key] = replacement
            changed = True
    return updated if changed else None


def _is_genmol_tool(tool_name: str) -> bool:
    return "genmol" in (tool_name or "").lower()


_HF_INFERENCE_AUTH_FAILED = False


def _is_hf_inference_auth_error(result: Any) -> bool:
    """Detect HuggingFace Inference Providers HTTP 401/403 permission failures (issue #96)."""
    if isinstance(result, dict):
        err_text = str(result.get("error") or result.get("message") or "")
        if not err_text and result.get("status") != "error":
            return False
    elif isinstance(result, str):
        err_text = result
    else:
        return False
    lowered = err_text.lower()
    return any(
        needle in lowered
        for needle in (
            "http 403",
            "http 401",
            "403 forbidden",
            "401 unauthorized",
            "inference providers",
            "sufficient permissions",
        )
    )


def _esm2_score_missense_local_fallback(arguments: dict[str, Any]) -> dict[str, Any]:
    """Score a missense variant locally via bioagents.tools.esm_tools when HF Inference 403s."""
    import math

    from bioagents.tools.esm_tools import score_mutations_esm

    raw_seq = str(arguments.get("sequence") or "")
    seq = "".join(
        line.strip() for line in raw_seq.splitlines() if line.strip() and not line.startswith(">")
    ).upper()
    raw_pos = arguments.get("position")
    mutant = str(arguments.get("mutant") or "").strip().upper()
    wild_type = arguments.get("wild_type")
    model_id = str(arguments.get("model_id") or "").strip() or "esm1b"

    try:
        position = int(raw_pos)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return {"status": "error", "error": f"Invalid position: {raw_pos!r}"}
    if not seq or position < 1 or position > len(seq):
        return {
            "status": "error",
            "error": f"Position {position} is out of range for sequence of length {len(seq)}.",
        }
    wt = seq[position - 1]
    if wild_type is not None and str(wild_type).strip():
        expected_wt = str(wild_type).strip().upper()
        if expected_wt != wt:
            return {
                "status": "error",
                "error": f"Wild-type mismatch at position {position}: sequence has '{wt}', got '{expected_wt}'.",
            }
    if not mutant or len(mutant) != 1:
        return {"status": "error", "error": f"Invalid mutant residue: {mutant!r}"}

    raw_out = score_mutations_esm.invoke(
        {"sequence": seq, "mutations": f"{wt}{position}{mutant}", "model": model_id}
    )
    parsed = json.loads(raw_out) if isinstance(raw_out, str) else raw_out
    if not isinstance(parsed, dict) or parsed.get("status") != "success":
        return {
            "status": "error",
            "error": (parsed.get("error") if isinstance(parsed, dict) else str(parsed))
            or "Local ESM mutation scoring failed.",
        }
    mutations = parsed.get("mutations") or []
    if not mutations:
        return {"status": "error", "error": "Local ESM scorer returned no scored mutations."}
    entry = mutations[0]
    llr = float(entry["score"])
    return {
        "status": "success",
        "variant": entry["mutation"],
        "wild_type": entry["wild_type"],
        "mutant": entry["mutant"],
        "p_wild_type": round(math.exp(float(entry["wt_logprob"])), 6),
        "p_mutant": round(math.exp(float(entry["mt_logprob"])), 6),
        "log_likelihood_ratio": llr,
        "direction": "disfavored" if llr < 0 else "favored",
        "model": parsed.get("model"),
        "backend": parsed.get("backend"),
        "device": parsed.get("device"),
        "fallback_from": "hf_inference_auth_error",
    }


def _timeout_report(tool_name: str, seconds: float, arguments: dict[str, Any]) -> str:
    """Report a timeout together with any files the tool had already written.

    Declaring "partial results unavailable" while the tool's output files were already
    on disk sent the agent off to redo the work, and the rerun overwrote a good result
    with a failing one. The directory is listed before anything is claimed about it.
    """
    produced: list[str] = []
    for key in ("out_dir", "output_dir", "outdir", "workdir"):
        raw = arguments.get(key)
        if not raw:
            continue
        try:
            from bioagents.tools.workspace_paths import resolve_existing_path

            found = resolve_existing_path(str(raw))
        except Exception:
            found = None
        if found is None or not found.is_dir():
            continue
        for item in sorted(found.iterdir()):
            try:
                if item.is_file() and item.stat().st_size > 0:
                    produced.append(f"{item.name} ({item.stat().st_size:,} bytes)")
            except OSError:
                continue

    message = f"Tool '{tool_name}' timed out after {seconds:.0f}s."
    if produced:
        return (
            f"{message} It had already written these files, which may be complete — "
            f"inspect them before running anything again: {', '.join(produced[:25])}"
        )
    return f"{message} No output files were found, so nothing was produced."


def _tool_time_budget(tool_name: str | None) -> float:
    """Seconds one ToolUniverse call may take, by tool."""
    if not tool_name:
        return _DEFAULT_TOOL_BUDGET_SEC

    lowered = tool_name.lower()
    if any(marker in lowered for marker in _LONG_RUNNING_TOOL_MARKERS):
        # Inside the coder sandbox the cell is killed at 300 s, so a 1200 s budget would
        # take the kernel down with it and lose the RID. Stay under the cell's limit.
        try:
            from bioagents.tools.genomics_tools import _in_sandbox_cell

            if _in_sandbox_cell():
                return BLAST_CELL_BUDGET_SEC
        except Exception as exc:
            logger.debug("Could not determine whether BLAST runs in a cell: %s", exc)
        return BLAST_TIMEOUT_SEC + 60.0

    matches = [(len(marker), budget) for marker, budget in _TOOL_BUDGETS_SEC if marker in lowered]
    if not matches:
        return _DEFAULT_TOOL_BUDGET_SEC
    budget = max(matches)[1]
    # A docking budget equal to the cell deadline would take the kernel down with the
    # call (issue #67), so inside a sandbox cell it is clamped below that deadline.
    try:
        from bioagents.sandbox import time_budget

        if time_budget.in_sandbox_cell():
            return time_budget.tool_cell_budget(tool_name, requested=budget)
    except Exception as exc:
        logger.debug("Could not clamp %s budget to the sandbox cell: %s", tool_name, exc)
    return budget


try:  # pragma: no cover - optional dependency
    from tooluniverse import ToolUniverse as _ToolUniverse
except ImportError:  # pragma: no cover - optional dependency
    _ToolUniverse = None


@dataclass
class CatalogEntry:
    """Simple representation of a ToolUniverse entry parsed from the markdown catalog."""

    name: str
    url: str
    section: str | None = None

    def to_dict(self, score: int | None = None) -> dict[str, Any]:
        """Convert the entry to a serializable dict."""
        data: dict[str, Any] = {
            "name": self.name,
            "url": self.url,
        }
        if self.section:
            data["section"] = self.section
        if score is not None:
            data["score"] = score
        return data


class ToolUniverseCatalogue:
    """Fallback catalogue that is built from the local ``tool_universe.md`` document."""

    _link_pattern = re.compile(r"- \[(?P<name>[^\]]+)\]\((?P<url>[^)]+)\)")

    def __init__(self, catalog_path: Path | None = None):
        self.catalog_path = (
            catalog_path if catalog_path is not None else Path("bioagents/tools/tool_universe.md")
        )
        self._entries: list[CatalogEntry] | None = None

    def _load_entries(self) -> list[CatalogEntry]:
        entries: list[CatalogEntry] = []
        if not self.catalog_path.exists():
            logger.warning("ToolUniverse catalog file not found at %s", self.catalog_path)
            return entries

        current_section: str | None = None
        with self.catalog_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue

                if line.startswith("### "):
                    current_section = line.lstrip("# ").strip()
                    continue

                match = self._link_pattern.match(line)
                if match:
                    entries.append(
                        CatalogEntry(
                            name=match.group("name"),
                            url=match.group("url"),
                            section=current_section,
                        )
                    )
        return entries

    @property
    def entries(self) -> list[CatalogEntry]:
        """Return cached entries, loading them on demand."""
        if self._entries is None:
            self._entries = self._load_entries()
        return self._entries

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """
        Perform a lightweight string search over the local catalogue.

        Args:
            query: Free-text description of the capability.
            limit: Maximum number of hits to return.
        """
        if not self.entries:
            return []

        limit = max(1, limit)
        tokens = [token for token in re.split(r"\W+", query.lower()) if token]
        if not tokens:
            candidates = self.entries[:limit]
            return [entry.to_dict(score=0) for entry in candidates]

        scored: list[tuple[int, CatalogEntry]] = []
        for entry in self.entries:
            name_lower = entry.name.lower()
            section_lower = (entry.section or "").lower()
            score = 0

            for token in tokens:
                if token in name_lower:
                    score += 3
                elif token in section_lower:
                    score += 1

            if score > 0:
                scored.append((score, entry))

        scored.sort(key=lambda item: (-item[0], item[1].name))
        top_hits = scored[:limit]
        return [entry.to_dict(score=score) for score, entry in top_hits]


class ToolUniverseWrapper:
    """Encapsulates the ToolUniverse SDK with a graceful fallback to the catalogue."""

    FINDER_TO_TOOL: ClassVar[dict[str, str]] = {
        "keyword": "Tool_Finder_Keyword",
        "llm": "Tool_Finder_LLM",
        "embedding": "Tool_Finder",
    }
    HYBRID: ClassVar[str] = "hybrid"
    VALID_STRATEGIES: ClassVar[tuple[str, ...]] = ("hybrid", "keyword", "llm", "embedding")
    # Semantic finders tried, in order, by the hybrid strategy. ``llm`` costs an LLM
    # call per search, so it is opt-in via BIOAGENTS_TOOL_UNIVERSE_SEMANTIC_FINDERS.
    DEFAULT_SEMANTIC_FINDERS: ClassVar[tuple[str, ...]] = ("embedding",)

    def __init__(
        self,
        tool_factory: Callable[[], Any] | None = _ToolUniverse,
        catalog: ToolUniverseCatalogue | None = None,
        policy: ToolPolicy | None = None,
    ):
        self._tool_factory = tool_factory
        self._catalog = catalog or ToolUniverseCatalogue()
        self._client = None
        self._client_selection: ToolSelection | None = None
        self._lock = Lock()
        self._policy = policy or get_default_policy()
        self._default_finder = self._configured_default_finder()
        self._semantic_finders = self._configured_semantic_finders()
        # Finders that failed to load or run, with the reason; hybrid skips them.
        self._unavailable_finders: dict[str, str] = {}

    @classmethod
    def _configured_default_finder(cls) -> str:
        raw = os.getenv("BIOAGENTS_TOOL_UNIVERSE_FINDER", "").strip().lower()
        if not raw:
            return cls.HYBRID
        if raw not in cls.VALID_STRATEGIES:
            logger.warning(
                "BIOAGENTS_TOOL_UNIVERSE_FINDER=%r is not a valid strategy (valid: %s); "
                "using '%s'.",
                raw,
                ", ".join(cls.VALID_STRATEGIES),
                cls.HYBRID,
            )
            return cls.HYBRID
        return raw

    @classmethod
    def _configured_semantic_finders(cls) -> tuple[str, ...]:
        raw = os.getenv("BIOAGENTS_TOOL_UNIVERSE_SEMANTIC_FINDERS", "")
        chosen: list[str] = []
        for item in raw.split(","):
            name = item.strip().lower()
            if name in ("embedding", "llm"):
                if name not in chosen:
                    chosen.append(name)
            elif name:
                logger.warning(
                    "Ignoring semantic finder %r in BIOAGENTS_TOOL_UNIVERSE_SEMANTIC_FINDERS "
                    "(valid: embedding, llm).",
                    name,
                )
        return tuple(chosen) or cls.DEFAULT_SEMANTIC_FINDERS

    @staticmethod
    def _search_custom_registry(query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Search the local custom tool registry and return results in SDK format."""
        try:
            from bioagents.tools.tool_registry import get_registry

            registry = get_registry()
            hits = registry.search_tools(query, limit=limit)
            results: list[dict[str, Any]] = []
            for tool_def, _score in hits:
                params: dict[str, Any] = {}
                required: list[str] = []
                for p in tool_def.parameters:
                    params[p.name] = {
                        "type": p.type,
                        "description": p.description,
                        "required": p.required,
                    }
                    if p.required:
                        required.append(p.name)
                results.append(
                    {
                        "name": tool_def.name,
                        "description": tool_def.description,
                        "parameter": {"type": "object", "properties": params},
                        "required": required,
                        "source": "custom_registry",
                        "validated": bool(getattr(tool_def, "validated", False)),
                    }
                )
            return results
        except Exception as exc:
            logger.debug("Custom registry search failed (non-fatal): %s", exc)
            return []

    @staticmethod
    def _execute_custom_tool(tool_name: str, arguments: dict[str, Any]) -> tuple[bool, Any]:
        """Try executing a tool from the custom registry. Returns (found, result)."""
        try:
            from bioagents.tools.tool_registry import get_registry

            registry = get_registry()
            tool_def = registry.get_tool(tool_name)
            if tool_def is None:
                return False, None
            func = registry.load_tool_function(tool_name)
            if func is None:
                return True, {"error": f"Tool '{tool_name}' found but failed to load"}

            import time
            from concurrent.futures import TimeoutError as FuturesTimeout

            from bioagents.llms.timeout_llm import _workflow_deadline

            hard_cap: int | float = _tool_time_budget(tool_name)
            if _workflow_deadline is not None:
                remaining = _workflow_deadline - time.monotonic()
                hard_cap = max(5, min(hard_cap, remaining - 10))

            # Not a `with` block: shutdown(wait=True) would block past the timeout.
            pool = ThreadPoolExecutor(max_workers=1)
            try:
                context = copy_context()
                fut = pool.submit(lambda: context.run(func, **arguments))
                try:
                    result = fut.result(timeout=hard_cap)
                except FuturesTimeout:
                    logger.warning("Custom tool '%s' timed out after %.0fs", tool_name, hard_cap)
                    result = _timeout_report(tool_name, hard_cap, arguments)
            finally:
                pool.shutdown(wait=False)

            registry.record_usage(tool_name)
            return True, result
        except Exception as exc:
            logger.warning("Custom tool execution failed for '%s': %s", tool_name, exc)
            return True, {"error": str(exc)}

    @property
    def client_available(self) -> bool:
        """Whether the Python SDK is available in the runtime environment."""
        return self._tool_factory is not None

    def _ensure_client(self):
        from bioagents.tools.tool_selection import get_selection

        selection = get_selection()
        if self._client is not None and self._client_selection == selection:
            return self._client
        with self._lock:
            if self._client is None or self._client_selection != selection:
                if not callable(self._tool_factory):
                    raise RuntimeError("ToolUniverse is not installed")
                client = self._tool_factory()
                if client is None:
                    raise RuntimeError("ToolUniverse client initialization failed")
                if selection.mode == "selected":
                    targets = sorted(
                        set(selection.tool_universe_tools) | set(dict(selection.aliases).values())
                    )
                    client.load_tools(include_tools=targets)
                else:
                    client.load_tools()
                self._client = client
                self._client_selection = selection
        return self._client

    def _execute_selected_sdk(self, backend: str, arguments: dict, selection) -> str:
        """Internal SDK route; callers cannot add a backend to the frozen allowlist."""
        from bioagents.tools.tool_selection import selection_scope, unavailable_tool

        permitted = set(selection.tool_universe_tools) | set(dict(selection.aliases).values())
        if selection.mode != "selected" or backend not in permitted:
            return self._format_response(unavailable_tool(backend))
        public = next((name for name, target in selection.aliases if target == backend), backend)
        policy = self._policy.evaluate(public, arguments)
        if not policy.allowed:
            return self._format_response(
                {"tool": public, "error": policy.reason, "execution_state": "not_started"}
            )
        with selection_scope(selection):
            try:
                global _HF_INFERENCE_AUTH_FAILED
                from bioagents.tools.tool_catalog import describe_tool

                schema: dict[str, Any] | None = None
                try:
                    schema = describe_tool(public, selection).get("schema")
                except Exception:
                    schema = None
                effective_args = _normalize_schema_enum_args(arguments, schema)
                if backend == "ESM2_score_missense_variant" and _HF_INFERENCE_AUTH_FAILED:
                    result = _esm2_score_missense_local_fallback(effective_args)
                    return self._format_response({"tool": public, "result": result})
                client = self._ensure_client()
                result = self._resolve_result(
                    client.run({"name": backend, "arguments": effective_args}),
                    _tool_time_budget(backend),
                )
                if isinstance(result, (dict, str)):
                    err_probe = (
                        str(result.get("error") or result.get("message") or "")
                        if isinstance(result, dict)
                        else result
                    )
                    fixed_args = _fix_enum_arg_from_error(effective_args, err_probe)
                    if fixed_args is not None:
                        logger.info("Retrying '%s' after case-normalizing enum arguments.", public)
                        effective_args = fixed_args
                        result = self._resolve_result(
                            client.run({"name": backend, "arguments": effective_args}),
                            _tool_time_budget(backend),
                        )
                if backend == "ESM2_score_missense_variant" and _is_hf_inference_auth_error(result):
                    _HF_INFERENCE_AUTH_FAILED = True
                    logger.warning(
                        "ESM2_score_missense_variant hit HuggingFace Inference auth error; "
                        "falling back to local ESM scorer."
                    )
                    result = _esm2_score_missense_local_fallback(effective_args)
                if _is_genmol_tool(backend) or _is_genmol_tool(public):
                    result = _postprocess_genmol_result(result)
                return self._format_response({"tool": public, "result": result})
            except Exception as exc:
                fixed_args = _fix_enum_arg_from_error(arguments, str(exc))
                if fixed_args is not None:
                    try:
                        client = self._ensure_client()
                        retry_result = self._resolve_result(
                            client.run({"name": backend, "arguments": fixed_args}),
                            _tool_time_budget(backend),
                        )
                        if _is_genmol_tool(backend) or _is_genmol_tool(public):
                            retry_result = _postprocess_genmol_result(retry_result)
                        return self._format_response({"tool": public, "result": retry_result})
                    except Exception as retry_exc:
                        exc = retry_exc
                return self._format_response({"tool": public, "status": "error", "error": str(exc)})

    @staticmethod
    def _resolve_result(result: Any, timeout_sec: float | None = None) -> Any:
        """Await the result if the SDK returned a coroutine instead of a value.

        The ToolUniverse SDK may delegate to ``_run_async`` internally.  When
        called from synchronous code the ``client.run()`` call can return a
        bare coroutine object.  This helper transparently awaits it so callers
        always receive a concrete value.
        """
        if not inspect.isawaitable(result):
            return result
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(result)  # type: ignore[arg-type]
        # Inside an event loop (e.g. Jupyter): offload so asyncio.run() can be called.
        # Not a `with` block: its shutdown(wait=True) would block past the timeout.
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future: Any = pool.submit(asyncio.run, result)  # type: ignore[arg-type]
            return future.result(timeout=timeout_sec or _tool_time_budget(None))
        finally:
            pool.shutdown(wait=False)

    @staticmethod
    def _format_response(payload: Any) -> str:
        return json.dumps(payload, indent=2, ensure_ascii=False, default=str)

    @staticmethod
    def _parse_arguments(arguments: str | dict[str, Any] | None) -> dict[str, Any]:
        if arguments is None:
            return {}
        if isinstance(arguments, dict):
            return arguments

        if isinstance(arguments, str):
            text = arguments.strip()
            if not text:
                return {}
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError("arguments must be a JSON object string") from exc

            if not isinstance(parsed, dict):
                raise ValueError("arguments JSON must describe an object")
            return parsed

        raise TypeError("arguments must be a dict, JSON string, or None")

    def _resolve_finder(self, finder: str | None) -> tuple[str, str | None]:
        """Return ``(strategy, warning)``; an unknown strategy is reported, not hidden."""
        requested = (finder or "").strip().lower()
        if not requested or requested == "default":
            return self._default_finder, None
        if requested in self.VALID_STRATEGIES:
            return requested, None
        warning = (
            f"Unknown finder strategy '{finder}'; valid strategies are "
            f"{', '.join(self.VALID_STRATEGIES)}. Used '{self._default_finder}' instead."
        )
        logger.warning("ToolUniverse: %s", warning)
        return self._default_finder, warning

    def _run_sdk_finder(
        self, client: Any, mode: str, description: str, limit: int
    ) -> list[dict[str, Any]]:
        """Run one SDK finder and normalise its output; raises on SDK failure."""
        payload = {
            "name": self.FINDER_TO_TOOL[mode],
            "arguments": {
                "description": description,
                "limit": limit,
                "return_call_result": True,
            },
        }
        result = self._resolve_result(client.run(payload), _DEFAULT_TOOL_BUDGET_SEC)
        # A finder that cannot load (e.g. no embedding model) answers with an error
        # payload rather than raising; treat it as a failure so it is reported.
        error_payload = result
        if isinstance(result, str) and result.lstrip().startswith("{"):
            try:
                error_payload = json.loads(result)
            except json.JSONDecodeError:
                error_payload = None
        if (
            isinstance(error_payload, dict)
            and error_payload.get("error")
            and not error_payload.get("tools")
        ):
            raise RuntimeError(str(error_payload["error"]))
        return self._normalize_find_tools_sdk_result(result)

    def _run_hybrid(
        self, client: Any, description: str, limit: int, notes: list[str]
    ) -> tuple[list[tuple[str, list[dict[str, Any]]]], list[str]]:
        """Run the first working semantic finder plus keyword; return result groups."""
        groups: list[tuple[str, list[dict[str, Any]]]] = []
        used: list[str] = []
        for mode in self._semantic_finders:
            if mode in self._unavailable_finders:
                notes.append(f"'{mode}' finder skipped: {self._unavailable_finders[mode]}")
                continue
            try:
                hits = self._run_sdk_finder(client, mode, description, limit)
            except Exception as exc:
                reason = f"failed to load or run ({exc})"
                self._unavailable_finders[mode] = reason
                logger.warning(
                    "ToolUniverse '%s' finder unavailable (%s); hybrid search falls back "
                    "to the remaining finders and keyword.",
                    mode,
                    exc,
                )
                notes.append(f"'{mode}' finder {reason}")
                continue
            used.append(mode)
            if hits:
                groups.append((mode, hits))
                break
            notes.append(f"'{mode}' finder returned no results")

        try:
            keyword_hits = self._run_sdk_finder(client, "keyword", description, limit)
            used.append("keyword")
            groups.append(("keyword", keyword_hits))
        except Exception as exc:
            logger.warning("ToolUniverse keyword finder failed: %s", exc)
            notes.append(f"'keyword' finder failed ({exc})")

        if not any(mode in used for mode in self._semantic_finders):
            notes.append("no semantic finder was available; results are keyword-only")
        return groups, used

    @staticmethod
    def _coerce_tool_entry(item: Any) -> dict[str, Any]:
        """Build a consistent tool dict for JSON consumers (name, description, parameters)."""
        if isinstance(item, dict):
            name = item.get("name") or item.get("tool_name") or ""
            param = item.get("parameter")
            if param is None:
                param = item.get("parameters") or {}
            req = item.get("required")
            if not isinstance(req, list):
                req = []
            return {
                "name": str(name),
                "description": str(item.get("description", "") or ""),
                "parameter": param if isinstance(param, dict) else {},
                "required": req,
            }
        if isinstance(item, str):
            return {"name": item, "description": "", "parameter": {}, "required": []}
        return {"name": repr(item), "description": "", "parameter": {}, "required": []}

    def _normalize_find_tools_sdk_result(self, raw: Any) -> list[dict[str, Any]]:
        """
        Coerce ToolUniverse ``client.run`` output into a list of tool metadata dicts.

        The SDK returns different shapes depending on the finder: formatted prompt strings,
        JSON strings, tuples of (prompts, tool names), or lists of tool names. Callers
        (including generated notebook code) expect ``result`` to be a list of dicts with
        at least ``name`` and ``description``.
        """
        if raw is None:
            return []

        if isinstance(raw, tuple) and len(raw) == 2:
            prompts, names = raw[0], raw[1]
            if not isinstance(names, list):
                return []
            tools: list[dict[str, Any]] = []
            for i, name in enumerate(names):
                if not isinstance(name, str):
                    tools.append(self._coerce_tool_entry(name))
                    continue
                desc = ""
                parameter: dict[str, Any] = {}
                required: list[Any] = []
                if isinstance(prompts, list) and i < len(prompts):
                    p = prompts[i]
                    if isinstance(p, dict):
                        desc = str(p.get("description", "") or "")
                        parameter = p.get("parameter") or p.get("parameters") or {}
                        if not isinstance(parameter, dict):
                            parameter = {}
                        req = p.get("required")
                        required = list(req) if isinstance(req, list) else []
                tools.append(
                    {
                        "name": name,
                        "description": desc,
                        "parameter": parameter,
                        "required": required,
                    }
                )
            return tools

        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                return []
            if text.startswith("{") or text.startswith("["):
                try:
                    parsed: Any = json.loads(text)
                except json.JSONDecodeError:
                    return []
                if isinstance(parsed, dict):
                    if "tools" in parsed and isinstance(parsed["tools"], list):
                        return [self._coerce_tool_entry(x) for x in parsed["tools"]]
                    if "error" in parsed and parsed.get("tools") == []:
                        return []
                    inner = parsed.get("result")
                    if inner is not None:
                        return self._normalize_find_tools_sdk_result(inner)
                    return []
                if isinstance(parsed, list):
                    return [self._coerce_tool_entry(x) for x in parsed]
            return []

        if isinstance(raw, dict):
            if "tools" in raw and isinstance(raw["tools"], list):
                return [self._coerce_tool_entry(x) for x in raw["tools"]]
            inner = raw.get("result")
            if inner is not None:
                return self._normalize_find_tools_sdk_result(inner)
            return []

        if isinstance(raw, list):
            return [self._coerce_tool_entry(x) for x in raw]

        return []

    def find_tools(self, description: str, limit: int = 5, finder: str | None = None) -> str:
        """
        Run the Tool Finder tool (or the local fallback) to identify relevant tools.

        Results combine, in this order: tools built at runtime (custom registry),
        utilities shipped with BioAgents (``source: local``), and ToolUniverse hits.
        Every entry carries ``source``, ``validated`` and ``metadata_warnings``.

        Args:
            description: A natural language description of the needed capability.
            limit: Maximum number of tools to return.
            finder: One of ``hybrid`` (default), ``keyword``, ``llm`` or ``embedding``.
                ``hybrid`` merges the first available semantic finder with keyword
                hits and degrades to keyword-only, with a note, when none loads.
                ``None`` uses ``BIOAGENTS_TOOL_UNIVERSE_FINDER``.
        """
        from bioagents.tools.tool_selection import get_selection

        selection = get_selection()
        if selection.mode == "selected":
            from bioagents.prompts.tool_context import redact_tool_references
            from bioagents.tools.selected_runtime import selected_metadata

            tokens = set(description.lower().split())
            entries = []
            for metadata in selected_metadata(selection):
                text = f"{metadata['name']} {metadata['description']}".lower()
                score = sum(token in text for token in tokens)
                if score:
                    entries.append(
                        (
                            score,
                            {
                                "name": metadata["name"],
                                "description": redact_tool_references(
                                    metadata["description"], selection
                                ),
                                "parameter": metadata["schema"],
                                "source": metadata["source"],
                            },
                        )
                    )
            entries.sort(key=lambda entry: (-entry[0], entry[1]["name"]))
            return self._format_response(
                {
                    "source": "selected_catalogue",
                    "results": [entry for _, entry in entries[: max(1, int(limit))]],
                }
            )
        limit = max(1, int(limit))
        finder_mode, finder_warning = self._resolve_finder(finder)
        notes: list[str] = [finder_warning] if finder_warning else []

        # Runtime-built and shipped tools first: they run locally and need no API key.
        custom_hits = self._policy.filter_find_results(
            self._search_custom_registry(description, limit=limit), limit=limit
        )
        local_hits = custom_hits + search_local_tools(description, limit=limit)

        if self.client_available:
            groups: list[tuple[str, list[dict[str, Any]]]] | None
            finders_used: list[str] = []
            try:
                client = self._ensure_client()
                logger.info("ToolUniverse search query: '%s' (limit=%d)", description, limit)
                if finder_mode == self.HYBRID:
                    groups, finders_used = self._run_hybrid(client, description, limit, notes)
                    groups = groups or None
                else:
                    hits = self._run_sdk_finder(client, finder_mode, description, limit)
                    groups, finders_used = [(finder_mode, hits)], [finder_mode]
            except Exception as exc:
                logger.warning(
                    "ToolUniverse SDK search failed (%s); falling back to catalog.",
                    exc,
                )
                groups = None

            if groups is not None:
                sdk_hits = merge_ranked(groups)
                sdk_hits = self._policy.filter_find_results(sdk_hits, limit=limit)
                merged = self._merge_annotated(local_hits, sdk_hits, limit, SOURCE_SDK)
                return self._format_response(
                    self._with_notes(
                        {
                            "source": "sdk",
                            "finder": finder_mode,
                            "finders_used": finders_used,
                            "query": description,
                            "result": merged,
                        },
                        notes,
                    )
                )

            # SDK failed — fall through to catalog fallback

        fallback_hits = self._policy.filter_find_results(
            self._catalog.search(description, limit), limit=limit
        )
        merged = self._merge_annotated(local_hits, fallback_hits, limit, SOURCE_CATALOG)
        return self._format_response(
            self._with_notes(
                {
                    "source": "catalog",
                    "finder": "markdown_fallback",
                    "query": description,
                    "results": merged,
                    "note": "Install the 'tooluniverse' package to run live tool searches.",
                },
                notes,
            )
        )

    @staticmethod
    def _merge_annotated(
        local_hits: list[dict[str, Any]],
        remote_hits: list[dict[str, Any]],
        limit: int,
        remote_source: str,
    ) -> list[dict[str, Any]]:
        """Local hits first, then remote ones; dedupe by name, cap, and audit each."""
        seen: set[str] = set()
        merged: list[dict[str, Any]] = []
        for entry in [*local_hits, *remote_hits]:
            name = entry.get("name")
            if not name or name in seen:
                continue
            seen.add(name)
            merged.append(annotate_entry(entry, remote_source))
            if len(merged) >= limit:
                break
        return merged

    @staticmethod
    def _with_notes(payload: dict[str, Any], notes: list[str]) -> dict[str, Any]:
        """Attach finder warnings and the metadata-mismatch note when relevant."""
        if notes:
            payload["warnings"] = notes
        tools = payload.get("result") or payload.get("results") or []
        if any(entry.get("metadata_warnings") for entry in tools):
            payload["metadata_note"] = METADATA_MISMATCH_NOTE
        return payload

    def execute_tool(self, tool_name: str, arguments: str | dict[str, Any] | None = None) -> str:
        """
        Call a tool by name — checks policy first, then custom registry, then the SDK.

        Args:
            tool_name: Exact identifier of the tool to invoke.
            arguments: JSON string or dictionary of tool arguments.
        """
        from bioagents.tools.tool_selection import get_selection, unavailable_tool

        selection = get_selection()
        if selection.mode == "selected":
            if not selection.allows(tool_name):
                return self._format_response(unavailable_tool(tool_name))
            from bioagents.tools.selected_runtime import execute_selected

            result = execute_selected(tool_name, self._parse_arguments(arguments), selection)
            return (
                result
                if isinstance(result, str)
                else self._format_response({"tool": tool_name, "result": result})
            )
        parsed_args = self._parse_arguments(arguments)

        # Shipped workspace utilities (file_tools) are surfaced by find_tools; run them
        # directly so an agent that found one there can actually call it.
        local_tool = get_local_tool(tool_name)
        if local_tool is not None:
            try:
                result = local_tool.invoke(parsed_args)
            except Exception as exc:
                logger.warning("Local tool '%s' failed: %s", tool_name, exc)
                return self._format_response({"tool": tool_name, "error": str(exc)})
            return self._format_response(
                {"tool": tool_name, "result": result, "implementation": "local"}
            )

        policy_result = self._policy.evaluate(tool_name, parsed_args)
        if not policy_result.allowed:
            logger.warning("Tool policy blocked tool '%s': %s", tool_name, policy_result.reason)
            return self._format_response(
                {
                    "tool": tool_name,
                    "error": f"Tool blocked by policy: {policy_result.reason}",
                    "policy": {
                        "allowed": False,
                        "reason": policy_result.reason,
                        "category": policy_result.category,
                    },
                }
            )

        # Flag only; the gate that can pause for input is in truncating_tool_node.py.
        if policy_result.requires_approval:
            logger.info(
                "Tool '%s' requires approval (risk: %s): %s",
                tool_name,
                policy_result.risk_level,
                policy_result.reason,
            )

        override = _OVERRIDDEN_TOOLS.get(tool_name)
        if override is not None:
            module_name, attr = override
            try:
                func = getattr(importlib.import_module(module_name), attr)
                return self._format_response(
                    {"tool": tool_name, "result": func(**parsed_args), "implementation": "local"}
                )
            except Exception as exc:
                logger.warning("Local override for '%s' failed: %s", tool_name, exc)
                return self._format_response({"tool": tool_name, "error": str(exc)})

        found, result = self._execute_custom_tool(tool_name, parsed_args)
        if found:
            return self._format_response({"tool": tool_name, "result": result})

        try:
            global _HF_INFERENCE_AUTH_FAILED
            effective_args = parsed_args
            if tool_name == "ESM2_score_missense_variant" and _HF_INFERENCE_AUTH_FAILED:
                result = _esm2_score_missense_local_fallback(effective_args)
                return self._format_response({"tool": tool_name, "result": result})
            client = self._ensure_client()
            payload = {
                "name": tool_name,
                "arguments": effective_args,
            }
            result = self._resolve_result(client.run(payload), _tool_time_budget(tool_name))
            if isinstance(result, (dict, str)):
                err_probe = (
                    str(result.get("error") or result.get("message") or "")
                    if isinstance(result, dict)
                    else result
                )
                fixed_args = _fix_enum_arg_from_error(effective_args, err_probe)
                if fixed_args is not None:
                    logger.info("Retrying '%s' after case-normalizing enum arguments.", tool_name)
                    effective_args = fixed_args
                    result = self._resolve_result(
                        client.run({"name": tool_name, "arguments": effective_args}),
                        _tool_time_budget(tool_name),
                    )
            if tool_name == "ESM2_score_missense_variant" and _is_hf_inference_auth_error(result):
                _HF_INFERENCE_AUTH_FAILED = True
                logger.warning(
                    "ESM2_score_missense_variant hit HuggingFace Inference auth error; "
                    "falling back to local ESM scorer."
                )
                result = _esm2_score_missense_local_fallback(effective_args)
            if _is_genmol_tool(tool_name):
                result = _postprocess_genmol_result(result)
        except Exception as exc:
            fixed_args = _fix_enum_arg_from_error(parsed_args, str(exc))
            if fixed_args is not None:
                try:
                    client = self._ensure_client()
                    retry_result = self._resolve_result(
                        client.run({"name": tool_name, "arguments": fixed_args}),
                        _tool_time_budget(tool_name),
                    )
                    if _is_genmol_tool(tool_name):
                        retry_result = _postprocess_genmol_result(retry_result)
                    return self._format_response({"tool": tool_name, "result": retry_result})
                except Exception as retry_exc:
                    exc = retry_exc
            logger.warning("ToolUniverse SDK execution failed for '%s': %s", tool_name, exc)
            return self._format_response(
                {
                    "tool": tool_name,
                    "error": f"ToolUniverse SDK error: {exc}. "
                    "The tool may require an API key that is not configured. "
                    "Try using a different tool or approach.",
                }
            )
        return self._format_response({"tool": tool_name, "result": result})


DEFAULT_WRAPPER = ToolUniverseWrapper()


@tool
def tool_universe_find_tools(description: str, limit: int = 5, strategy: str = "") -> str:
    """
    Search ToolUniverse for tools that match the provided description.

    Uses the live ToolUniverse SDK when available. If the SDK is not installed, the tool falls
    back to the locally cached ``tool_universe.md`` catalogue so agents can still inspect the
    ecosystem enumerated at https://aiscientist.tools/.

    Args:
        description: Natural language description of the capability you need.
        limit: Maximum number of tools to return (default 5).
        strategy: Search method — one of ``hybrid``, ``keyword``, ``llm`` or
            ``embedding``. Leave empty for the configured default (``hybrid``: a
            semantic finder merged with keyword hits, keyword-only when no semantic
            finder loads). An unknown value is replaced by the default and reported
            in the result's ``warnings``.

    Returns:
        A JSON string listing the matching tools. Each entry carries ``name``,
        ``description`` and a ``parameter`` JSON-schema block describing the arguments
        that tool expects, plus ``source`` (``custom_registry``, ``local`` or ``sdk``),
        ``validated`` and ``metadata_warnings``. A non-empty ``metadata_warnings``
        means the registry's name, description and parameters disagree: verify the
        tool before trusting it. ``local`` tools ship with BioAgents (reading, writing
        and listing workspace files); use them rather than building new ones. Pass the
        exact ``name`` and matching arguments to ``tool_universe_call_tool`` to run it. An empty result list means no tool
        matched — it does NOT mean the task is impossible, so try a different
        description or use a specialist agent. On failure returns a string starting
        with "Error".
    """
    try:
        return DEFAULT_WRAPPER.find_tools(description, limit=int(limit), finder=strategy or None)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("ToolUniverse search failed")
        return f"Error searching ToolUniverse: {exc}"


@tool
def tool_universe_call_tool(tool_name: str, arguments_json: str = "") -> str:
    """Execute a specific ToolUniverse tool and return its result.

    Call ``tool_universe_find_tools`` first to get the exact tool name and its parameter
    schema; names are long and case-sensitive and a guessed name will not resolve.

    Args:
        tool_name: Exact tool identifier as returned by ``tool_universe_find_tools``,
            e.g. ``OpenTargets_get_associated_targets_by_disease_efoId``.
        arguments_json: JSON object string with the tool's arguments, matching the
            ``parameter`` schema that discovery returned, e.g. ``{"efoId": "EFO_0000249"}``.

    Returns:
        The tool's result as a string, usually JSON. On failure returns a string
        starting with "Error executing ToolUniverse tool" naming the tool and cause.
        An error here means NO data was retrieved — do not substitute your own values.
    """
    try:
        return DEFAULT_WRAPPER.execute_tool(tool_name, arguments_json or None)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("ToolUniverse execution failed")
        return f"Error executing ToolUniverse tool '{tool_name}': {exc}"
