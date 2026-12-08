"""Shared helpers for offline golden harnesses (G1 now; reusable by G2/G4 scripts).

Canonicalization rules: ``frozenset``/``set`` are sorted (hash-seed invariant), while ``list`` and
``tuple`` keep their exact order. Files are written as UTF-8 without BOM using LF newlines.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import json
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

from pydantic import BaseModel

SCHEMA_VERSION = "1.0"
VARIANTS: tuple[str, ...] = ("M_v2", "K_v2", "S_v2")
REPO_ROOT = Path(__file__).resolve().parents[1]

_BOM = b"\xef\xbb\xbf"
_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:(?:/|\\)")
_DROPPED_TRACE_FIELDS = frozenset({"started_ms", "latency_ms"})

_CANDIDATE_MODULES: tuple[str, ...] = (
    "evidence_route.policy",
    "evidence_route.security",
    "evidence_route.shared.untrusted_text",
    "evidence_route.orchestrator.engine",
    "evidence_route.orchestrator.single_agent",
    "evidence_route.orchestrator.verifier",
    "evidence_route.orchestrator.verify_pipeline",
)
_GUARD_NAMES = frozenset(
    {
        "inspect_and_normalize_query",
        "inspect_untrusted_text",
        "infer_allowed_agents",
        "check_tool_dispatch",
        "check_output_safety",
    }
)


def ensure_repo_importable() -> None:
    """Make ``eval`` and ``evidence_route`` importable when run as a plain script."""
    for entry in (REPO_ROOT / "src", REPO_ROOT):
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))


# --- canonicalization and byte format ---------------------------------------------------------


def _sort_key(item: Any) -> str:
    return json.dumps(item, sort_keys=True, ensure_ascii=False)


def _canon_scalar(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool | int | str):
        return obj
    if isinstance(obj, Decimal):
        return {"decimal": format(obj.normalize(), "f")}
    if isinstance(obj, Enum):
        return canon(obj.value)
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, datetime | date):
        return obj.isoformat()
    if isinstance(obj, float):
        return obj if obj == obj and abs(obj) != float("inf") else repr(obj)
    raise TypeError(f"Cannot canonicalize {type(obj).__name__}.")


_NO_DEFAULT = object()  # v3 contract fields left at their default stay out of v2 goldens
_V3_DEFAULT_CONTRACT_FIELDS: dict[tuple[str, str], Any] = dict.fromkeys(
    [("SubTask", "bindings"), ("ExecutionPlan", "rule_steps")], ()
) | {("PolicyInput", k): () for k in ("mandatory_missing_keys", "optional_missing_keys")}
_V3_DEFAULT_CONTRACT_FIELDS[("PolicyInput", "query_scope")] = "specific_transaction"


def canon(obj: Any) -> Any:
    """Convert to plain JSON data: sets sorted, sequences kept in order, Decimal tagged."""
    if isinstance(obj, BaseModel):
        cls_name = type(obj).__name__
        return {
            name: canon(val)
            for name in type(obj).model_fields
            for val in (getattr(obj, name),)
            if (tuple(val) if isinstance(val, list) else val)
            != _V3_DEFAULT_CONTRACT_FIELDS.get((cls_name, name), _NO_DEFAULT)
        }
    if isinstance(obj, set | frozenset):
        return sorted((canon(item) for item in obj), key=_sort_key)
    if isinstance(obj, Mapping):
        return {str(key): canon(value) for key, value in obj.items()}
    if isinstance(obj, list | tuple):
        return [canon(item) for item in obj]
    return _canon_scalar(obj)


def dump_bytes(obj: Any) -> bytes:
    """Serialize JSON data as UTF-8 (no BOM), LF, sorted keys, 2-space indent."""
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)
    return (text + "\n").encode("utf-8")


def write_golden_bytes(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dump_bytes(obj))


def digest_record(record: Any) -> str:
    return hashlib.sha256(dump_bytes(record)).hexdigest()


def _iter_strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield str(key)
            yield from _iter_strings(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item)


def find_format_violations(data: bytes) -> list[str]:
    """Report BOM, CR, and absolute/backslash path leaks without echoing any content."""
    problems: list[str] = []
    if data.startswith(_BOM):
        problems.append("utf8_bom")
    if bytes([13]) in data:
        problems.append("carriage_return")
    try:
        strings = list(_iter_strings(json.loads(data)))
    except ValueError:
        strings = [data.decode("utf-8", errors="replace")]
    if any(_DRIVE_RE.search(item) for item in strings):
        problems.append("windows_drive_path")
    if any("\\" in item for item in strings):
        problems.append("backslash_path")
    if any("multi-agent-assistant" in item for item in strings):
        problems.append("repo_path_leak")
    return problems


def first_diff(left: Any, right: Any, path: str = "$") -> str | None:
    """Return the JSON path of the first difference (never the differing values)."""
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                return f"{path}.{key}"
            found = first_diff(left[key], right[key], f"{path}.{key}")
            if found is not None:
                return found
        return None
    if isinstance(left, list) and isinstance(right, list):
        for index, (lhs, rhs) in enumerate(zip(left, right, strict=False)):
            found = first_diff(lhs, rhs, f"{path}[{index}]")
            if found is not None:
                return found
        return None if len(left) == len(right) else f"{path}.len"
    return None if left == right else path


# --- boundary observation ---------------------------------------------------------------------


class RecordingPool:
    """Delegating ``MCPToolPool`` wrapper recording every dispatched call in start order."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def __aenter__(self) -> RecordingPool:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def reset(self) -> None:
        self.calls = []

    async def call_tool(self, **kwargs: Any) -> Any:
        entry: dict[str, Any] = {
            "role": kwargs.get("role"),
            "agent": kwargs.get("agent"),
            "tool": kwargs.get("tool"),
            "args": canon(kwargs.get("args", {})),
            "attached_receipt_ids": canon(list(kwargs.get("attached_receipt_ids", ()))),
        }
        self.calls.append(entry)
        result = await self._inner.call_tool(**kwargs)
        entry["status"] = result.status
        entry["warnings"] = canon(result.warnings)
        entry["evidence_ids"] = [ev.evidence_id for ev in result.evidence]
        entry["data"] = canon(result.data)
        return result


def _guard_result(name: str, result: Any) -> Any:
    if isinstance(result, str):
        return None
    if not isinstance(result, tuple):
        return canon(result)
    kept = [
        canon(item)
        for item in result
        if item is None
        or isinstance(item, bool | BaseModel)
        or (name == "check_tool_dispatch" and isinstance(item, str))
    ]
    return kept


def _policy_kind(fn: Callable[..., Any]) -> bool:
    return fn.__name__ == "decide_policy" or (fn.__name__ == "decide" and "policy" in fn.__module__)


class BoundarySpies:
    """Patch every loaded ``evidence_route.*`` reference to policy/guard entry points.

    Discovery is by function identity across all loaded modules, so it keeps observing the same
    functions after they move between modules.
    """

    def __init__(self) -> None:
        self.policy: list[dict[str, Any]] = []
        self.guard: list[dict[str, Any]] = []
        self._stack = ExitStack()

    def reset(self) -> None:
        self.policy = []
        self.guard = []

    def _wrap(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        is_policy = _policy_kind(fn)

        @functools.wraps(fn)
        def spy(*args: Any, **kwargs: Any) -> Any:
            result = fn(*args, **kwargs)
            if is_policy:
                policy_input = args[0] if args else kwargs.get("policy_input")
                self.policy.append(
                    {
                        "point": fn.__name__,
                        "input": canon(policy_input),
                        "default_clarification_question": kwargs.get(
                            "default_clarification_question"
                        ),
                        "decision": canon(result),
                    }
                )
            else:
                self.guard.append(
                    {
                        "point": fn.__name__,
                        "tool": kwargs.get("tool"),
                        "result": _guard_result(fn.__name__, result),
                    }
                )
            return result

        return spy

    def __enter__(self) -> BoundarySpies:
        for module_name in _CANDIDATE_MODULES:
            try:
                importlib.import_module(module_name)
            except ImportError:
                continue
        found: dict[int, tuple[Callable[..., Any], list[tuple[ModuleType, str]]]] = {}
        for module_name, module in list(sys.modules.items()):
            if module is None or not module_name.startswith("evidence_route"):
                continue
            for attr, value in list(vars(module).items()):
                if not inspect.isfunction(value) or not value.__module__.startswith(
                    "evidence_route"
                ):
                    continue
                if value.__name__ in _GUARD_NAMES or _policy_kind(value):
                    found.setdefault(id(value), (value, []))[1].append((module, attr))
        for fn, bindings in found.values():
            spy = self._wrap(fn)
            for module, attr in bindings:
                self._stack.enter_context(patch.object(module, attr, new=spy))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stack.close()


def make_counting_llm() -> Any:
    """Return a default offline replay client that counts attempted and successful calls."""
    from evidence_route.llm import ReplayLLMClient

    class CountingReplayLLM(ReplayLLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.attempts = 0
            self.successes = 0

        async def complete(self, *args: Any, **kwargs: Any) -> Any:
            self.attempts += 1
            response = await super().complete(*args, **kwargs)
            self.successes += 1
            return response

    return CountingReplayLLM()


def build_runner(variant: str, pool: Any, llm: Any) -> Any:
    from evidence_route.orchestrator.engine import OrchestratorEngine
    from evidence_route.orchestrator.single_agent import SingleAgentRunner

    if variant in ("M_v2", "K_v2", "M_v3", "K_v3"):
        return OrchestratorEngine(pool, variant="M" if variant[0] == "M" else "K", llm_client=llm)
    if variant in ("S_v2", "S_v3"):
        return SingleAgentRunner(pool, llm_client=llm)
    raise ValueError(f"Unsupported variant {variant!r}.")


def _trace_step(step: BaseModel) -> dict[str, Any]:
    return {k: v for k, v in canon(step).items() if k not in _DROPPED_TRACE_FIELDS}


def build_record(
    run_id: str,
    trace_id: str,
    result: Any,
    calls: Sequence[dict[str, Any]],
    spies: BoundarySpies,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "trace_id": trace_id,
        "response": canon(result.response),
        "evidence": [canon(item) for item in result.evidence],
        "plan": canon(result.plan) if result.plan is not None else None,
        "states_visited": list(result.states_visited),
        "trace": [_trace_step(step) for step in result.trace],
        "dispatched_calls": list(calls),
        "policy_decisions": list(spies.policy),
        "guard_verdicts": list(spies.guard),
    }


async def run_case(
    variant: str, case: Any, pool: RecordingPool, spies: BoundarySpies
) -> dict[str, Any]:
    """Run one case offline for one variant and return its canonical golden record."""
    run_id = f"golden_{variant}_{case.case_id}"
    trace_id = f"trace_{variant}_{case.case_id}"
    pool.reset()
    spies.reset()
    llm = make_counting_llm()
    runner = build_runner(variant, pool, llm)
    try:
        result = await runner.run(
            case.query,
            attached_receipt_ids=list(case.attached_receipt_ids),
            run_id=run_id,
            trace_id=trace_id,
        )
    except (TimeoutError, RuntimeError) as exc:
        return {
            "run_id": run_id,
            "trace_id": trace_id,
            "error": type(exc).__name__,
            "dispatched_calls": list(pool.calls),
            "policy_decisions": list(spies.policy),
            "guard_verdicts": list(spies.guard),
        }
    if llm.successes:
        raise AssertionError(f"{variant} {case.case_id}: offline run made LLM calls.")
    return build_record(run_id, trace_id, result, pool.calls, spies)
