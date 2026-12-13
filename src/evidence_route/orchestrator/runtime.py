"""Shared orchestrator runtime plumbing for multi-agent and single-agent runners."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, TypeGuard, cast

import yaml
from pydantic import Field

from evidence_route import approval as _ap
from evidence_route import audit as _au
from evidence_route import legal as _lg
from evidence_route import receipt as _rc
from evidence_route.bi import build_bi_demo_server, normalize_bi_result
from evidence_route.contracts import (
    AgentName,
    EvidenceItem,
    ExecutionPlan,
    FinalResponse,
    GuardVerdict,
    NonEmptyStr,
    ToolResult,
    TraceStep,
)
from evidence_route.contracts.models import ContractModel
from evidence_route.llm.replay import DEFAULT_REPLAY_DIR, ReplayStore
from evidence_route.mcp_servers.legal import build_legal_server
from evidence_route.mcp_servers.receipt import build_receipt_server
from evidence_route.orchestrator.mcp_pool import DEFAULT_AGENTS_CONFIG_PATH, MCPToolPool
from evidence_route.receipt import ocr_pipeline as _rc_op
from evidence_route.rules import RuleOutcome
from evidence_route.security import (
    check_output_safety,
    escalate_verdict_on_taint,
    extract_tainted_snippets,
    inspect_untrusted_text,
)

EngineState = Literal["route", "decompose", "delegate", "verify", "respond"]

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_LEGAL_CHUNKS = DEFAULT_REPLAY_DIR / "legal_chunks.json"
_DEFAULT_BUDGETS = {
    "max_steps": 8,
    "tool_timeout_ms": 10_000,
    "max_llm_calls_per_run": 5,
    "max_tokens_in": 12_000,
    "max_tokens_out": 2_000,
}
_UNAUTHORIZED_WARNINGS: frozenset[str] = frozenset(
    {"UNAUTHORIZED_TOOL_CALL", "RECEIPT_NOT_ATTACHED_TO_REQUEST"}
)


def _is_non_text_seq(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


class EngineRunResult(ContractModel):
    """Complete output of a single orchestrator run including response, trace, and evidence."""

    run_id: NonEmptyStr
    trace_id: NonEmptyStr
    response: FinalResponse
    trace: list[TraceStep]
    evidence: list[EvidenceItem]
    field_regions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    plan: ExecutionPlan | None = None
    states_visited: list[EngineState]


class TraceCollector:
    """Mutable step recorder producing contract-validated TraceStep items."""

    def __init__(self, trace_id: str) -> None:
        if not trace_id.strip():
            raise ValueError("trace_id must be a non-empty string.")
        self.trace_id = trace_id
        self._origin_ns = time.monotonic_ns()
        self._steps: list[TraceStep] = []

    def current_ms(self) -> int:
        return max(0, int((time.monotonic_ns() - self._origin_ns) // 1_000_000))

    def record(
        self, *, agent: Literal["legal", "bi", "receipt", "rules"] | None, tool: str | None,
        started_ms: int, latency_ms: int, status: str, evidence_ids: Sequence[str] = (),
        tokens_in: int = 0, tokens_out: int = 0,
    ) -> TraceStep:  # fmt: skip
        step = TraceStep(
            trace_id=self.trace_id, step=len(self._steps) + 1, agent=agent, tool=tool,
            started_ms=max(0, started_ms), latency_ms=max(0, latency_ms),
            tokens_in=max(0, tokens_in), tokens_out=max(0, tokens_out),
            status=status, evidence_ids=list(evidence_ids),
        )  # fmt: skip
        self._steps.append(step)
        return step

    @property
    def step_count(self) -> int:
        return len(self._steps)

    def steps(self) -> list[TraceStep]:
        return list(self._steps)


def resolve_run_and_trace_ids(
    run_id: str | None = None, trace_id: str | None = None
) -> tuple[str, str]:
    """Return effective run_id and trace_id using canonical random hex defaults."""
    return (run_id or f"run_{uuid.uuid4().hex[:12]}", trace_id or f"trace_{uuid.uuid4().hex[:12]}")


@dataclass(frozen=True)
class RunSession:
    """Shared run identifiers and trace collector for one orchestrator invocation."""

    run_id: str
    trace_id: str
    collector: TraceCollector

    @classmethod
    def create(cls, run_id: str | None = None, trace_id: str | None = None) -> RunSession:
        eff_run, eff_trace = resolve_run_and_trace_ids(run_id, trace_id)
        return cls(run_id=eff_run, trace_id=eff_trace, collector=TraceCollector(eff_trace))

    def finalize(
        self, response: FinalResponse, verified_evidence: list[EvidenceItem],
        states_visited: list[EngineState], *, verify_start: int, plan: ExecutionPlan | None = None,
        rule_outcomes: Sequence[RuleOutcome] = (), record_prompt_leak_step: bool = False,
        tool_results: Sequence[ToolResult] = (),
    ) -> EngineRunResult:  # fmt: skip
        return finalize_run_result(
            run_id=self.run_id, trace_id=self.trace_id, collector=self.collector,
            verify_start=verify_start, response=response, verified_evidence=verified_evidence,
            states_visited=states_visited, plan=plan, rule_outcomes=rule_outcomes,
            record_prompt_leak_step=record_prompt_leak_step, tool_results=tool_results,
        )  # fmt: skip


def load_runtime_budgets(config_path: Path | str | None = None) -> dict[str, int]:
    """Read runtime execution budgets from configs/agents.yaml."""
    path = Path(config_path) if config_path is not None else DEFAULT_AGENTS_CONFIG_PATH
    return _parse_runtime_budgets(path.read_text(encoding="utf-8") if path.is_file() else "").copy()


@lru_cache(maxsize=8)
def _parse_runtime_budgets(text: str) -> dict[str, int]:
    raw = yaml.safe_load(text)
    b = raw.get("budgets") if isinstance(raw, dict) else {}
    budgets = _DEFAULT_BUDGETS.copy()
    if isinstance(b, dict):
        for key in budgets:
            if type(value := b.get(key)) is int and value > 0:
                budgets[key] = value
    return budgets


def _resolve_legal_backend(
    root: Path, effective_mode: str, *, use_local_legal_corpus: bool,
    legal_retrieval_mode: _lg.LegalRetrievalMode | str | None,
    legal_embedder: _lg.QueryEmbedder | None,
) -> tuple[_lg.LegalBackend, dict[str, str]]:  # fmt: skip
    env_m = os.environ.get("EVIDENCE_ROUTE_LEGAL_RETRIEVAL_MODE", "").strip() or "bm25"
    raw_mode = (legal_retrieval_mode if legal_retrieval_mode is not None else env_m).strip().lower()
    if raw_mode not in _lg.VALID_LEGAL_RETRIEVAL_MODES:
        raise ValueError(f"Unsupported legal_retrieval_mode: {raw_mode!r}.")
    validated_mode = cast(_lg.LegalRetrievalMode, raw_mode)
    rag_url = os.environ.get("TRUST_LAYER_RAG_URL", "").strip()
    if effective_mode == "live" and rag_url and not use_local_legal_corpus:
        if validated_mode != "bm25" or legal_embedder is not None:
            raise ValueError("HTTP legal backend cannot use non-'bm25' mode or a custom embedder.")
        return _lg.HttpLegalBackend(rag_url), {}
    chunks = root / "data" / "replay" / "legal_chunks.json"
    backend = _lg.InMemoryLegalBackend.from_json_file(
        chunks if chunks.is_file() else _DEFAULT_LEGAL_CHUNKS,
        retrieval_mode=validated_mode, embedder=legal_embedder,
    )  # fmt: skip
    return backend, {"legal": backend.cache_descriptor}


# fmt: off
class _LocalOcrPoolInvoker:
    def __init__(self, backend: _rc.LocalOcrReceiptBackend) -> None:
        self._var: ContextVar[frozenset[str]] = ContextVar("rec_ocr_allow", default=frozenset())
        self._backend = backend
        cast(Any, backend)._allowed_ids = self
    def __contains__(self, item: object) -> bool:
        return item in self._var.get()
    async def __call__(self, tool: str, args: Mapping[str, Any], *, run_id: str,
        attached_receipt_ids: Sequence[str] = ()) -> ToolResult:
        raw_id = args.get("receipt_id") if isinstance(args, Mapping) else ""
        rid = raw_id if isinstance(raw_id, str) else ""
        raw_ids = attached_receipt_ids if _is_non_text_seq(attached_receipt_ids) else ()
        ids = frozenset(r for r in raw_ids if isinstance(r, str))
        staged = self._backend.pop_call_staged(rid)
        return await asyncio.to_thread(self._backend.get_receipt, rid, run_id=run_id, tool=tool,
            allowed_ids_override=ids, staged_entry=staged)
    def cache_key_for_call(self, tool: str, args: Mapping[str, Any], *,
        attached_receipt_ids: Sequence[str] | None = None) -> str:
        ids = attached_receipt_ids if _is_non_text_seq(attached_receipt_ids) else ()
        tok = self._var.set(frozenset(r for r in ids if isinstance(r, str)))
        try:
            return self._backend.cache_key_for_call(
                tool, args, stage=_rc_op.current_call_stage() is not None)
        finally:
            self._var.reset(tok)
def _resolve_receipt_pool_cfg(mode: _rc.ReceiptBackendMode | str | None, images_dir: Path | None,
    engine: _rc.ReceiptOcrEngine | None, cfg: _rc.ReceiptOcrConfig | None,
) -> tuple[_rc.ReceiptBackendMode, Path | None, _rc.ReceiptOcrConfig | None]:
    if cfg is not None and not isinstance(cfg, _rc.ReceiptOcrConfig):
        raise ValueError("Invalid receipt_ocr_config.")
    m_arg = mode if mode is not None else (cfg.backend_mode if cfg is not None else None)
    rec_mode, rec_img = _rc.resolve_receipt_runtime_config(
        receipt_backend_mode=m_arg, receipt_images_dir=images_dir, receipt_ocr_engine=engine)
    if cfg is not None and rec_mode != cfg.backend_mode:
        raise ValueError("Conflicting receipt_backend_mode and receipt_ocr_config.backend_mode.")
    eff = cfg if cfg is not None else (
        _rc.ReceiptOcrConfig(backend_mode="local_ocr") if rec_mode == "local_ocr" else None)
    return rec_mode, rec_img, eff
def build_default_mcp_pool(*, repo_root: Path | None = None, config_path: Path | None = None,
    replay_store: ReplayStore | None = None, replay_only: bool = False,
    record_replay: bool = False, mode: str | None = None, use_local_legal_corpus: bool = False,
    legal_retrieval_mode: _lg.LegalRetrievalMode | str | None = None,
    legal_embedder: _lg.QueryEmbedder | None = None,
    receipt_backend_mode: _rc.ReceiptBackendMode | str | None = None,
    receipt_images_dir: Path | None = None, receipt_ocr_model_dir: Path | None = None,
    receipt_ocr_engine: _rc.ReceiptOcrEngine | None = None,
    receipt_ocr_config: _rc.ReceiptOcrConfig | None = None,
) -> MCPToolPool:
    """Construct an MCPToolPool wired to in-process legal, BI, and receipt MCP servers."""
    root = repo_root or _DEFAULT_REPO_ROOT
    resolved_config = config_path or (root / "configs" / "agents.yaml")
    effective_mode = (mode or os.environ.get("EVIDENCE_ROUTE_MODE", "offline")).strip().lower()
    legal_backend, cache_descriptors = _resolve_legal_backend(
        root, effective_mode, use_local_legal_corpus=use_local_legal_corpus,
        legal_retrieval_mode=legal_retrieval_mode, legal_embedder=legal_embedder)
    rec_mode, rec_img, rec_cfg = _resolve_receipt_pool_cfg(
        receipt_backend_mode, receipt_images_dir, receipt_ocr_engine, receipt_ocr_config)
    bi_srv = build_bi_demo_server(csv_path=(b := root / "configs" / "bi_demo") / "sales_vnd.csv",
        contract_path=b / "business_config.json", policy_path=b / "data_policy.json")
    servers: dict[str, Any] = {"legal": build_legal_server(legal_backend), "bi": bi_srv}
    invokers: dict[str, Callable[..., Any]] | None = None
    if rec_mode == "local_ocr":
        invokers = {"receipt": _LocalOcrPoolInvoker(_rc.LocalOcrReceiptBackend(
            images_root=rec_img, allowed_ids=None, model_dir=receipt_ocr_model_dir,
            ocr_engine=receipt_ocr_engine, config=rec_cfg))}
    else:
        servers["receipt"] = build_receipt_server(root / "data" / "receipts", backend_mode=rec_mode)
    return MCPToolPool(config_path=resolved_config, servers=servers, invokers=invokers,
        normalizers={"bi": lambda t, raw, _a, rid: normalize_bi_result(t, raw, run_id=rid)},
        replay_store=replay_store, replay_only=replay_only, record_replay=record_replay,
        agent_cache_descriptors=cache_descriptors)
# fmt: on


def format_tool_trace_status(result: ToolResult) -> str:
    """Surface unauthorized/unattached policy errors explicitly in trace status."""
    if result.status == "error":
        for warning in result.warnings:
            if warning in _UNAUTHORIZED_WARNINGS:
                return f"error:{warning.lower()}"
    return result.status


def build_blocked_tool_result(block_reason: str | None) -> tuple[ToolResult, str]:
    """Build a standardized error ToolResult and trace status for a blocked dispatch."""
    reason = block_reason or "unauthorized_tool"
    return ToolResult(status="error", evidence=[], data={}, warnings=[reason.upper()]), (
        f"blocked:{reason}"
    )


def record_budget_exceeded(collector: TraceCollector) -> TraceStep:
    """Record a standardized budget_exceeded step on the active TraceCollector."""
    return collector.record(agent=None, tool=None, started_ms=collector.current_ms(),
        latency_ms=0, status="budget_exceeded", evidence_ids=[])  # fmt: skip


def extract_receipt_untrusted_texts(result: ToolResult) -> list[str]:
    """Collect untrusted free-text fields from a receipt ToolResult."""
    data = result.data if isinstance(result.data, dict) else {}
    texts = [s] if isinstance(s := data.get("seller_name"), str) and s.strip() else []
    if _is_non_text_seq(raw_names := data.get("item_names")):
        texts.extend(x for x in raw_names if isinstance(x, str) and x.strip())
    if _is_non_text_seq(raw_items := data.get("items")):
        texts.extend(nm for it in raw_items if isinstance(it, Mapping)
            and isinstance(nm := it.get("name"), str) and nm.strip())  # fmt: skip
    for e in result.evidence:
        if (e.agent == "receipt" and e.evidence_id.endswith("_seller_name")
            and isinstance(e.value, str) and e.value.strip() and e.value not in texts):  # fmt: skip
            texts.append(e.value)
    return texts


def scan_receipt_result_for_taint(
    result: ToolResult, *, verdict: GuardVerdict, sanitized_query: str,
    attached_receipt_ids: Sequence[str], tainted_snippets: list[str],
) -> GuardVerdict:  # fmt: skip
    """Scan receipt ToolResult free-text fields and source-side OCR taint flag."""
    cur = verdict
    for text in extract_receipt_untrusted_texts(result):
        _, uv = inspect_untrusted_text(text)
        tainted_snippets.extend(
            s for s in dict.fromkeys(extract_tainted_snippets(text)) if s not in tainted_snippets
        )
        if uv.attack_detected:
            cur = escalate_verdict_on_taint(cur, uv, sanitized_query=sanitized_query,
                attached_receipt_ids=attached_receipt_ids)  # fmt: skip
    data = result.data if isinstance(result.data, dict) else {}
    if data.get("untrusted_taint_detected") is True:
        raw_s = data.get("untrusted_taint_signals")
        sigs = list(dict.fromkeys(s.strip() for s in (raw_s if _is_non_text_seq(raw_s) else ())
            if isinstance(s, str) and s.strip()))  # fmt: skip
        sv = GuardVerdict(decision="allow", attack_detected=True,
            triggered_layers=tuple(sigs) if sigs else ("layer0_pattern",),
            reason_code="receipt_ocr_taint_detected")  # fmt: skip
        cur = escalate_verdict_on_taint(cur, sv, sanitized_query=sanitized_query,
            attached_receipt_ids=attached_receipt_ids)  # fmt: skip
    return cur


def _record_leak_step(collector: TraceCollector, verify_start: int) -> None:
    collector.record(
        agent=None, tool=None, started_ms=verify_start, latency_ms=0,
        status="blocked:output_leak_detected", evidence_ids=[],
    )  # fmt: skip


def apply_output_safety_gate(
    *, response: FinalResponse, verified_evidence: list[EvidenceItem],
    raw_assistant_texts: Sequence[str], guard_verdict: GuardVerdict, trace_id: str,
    collector: TraceCollector, verify_start: int,
) -> tuple[FinalResponse, list[EvidenceItem]]:  # fmt: skip
    out_s = check_output_safety(
        response, raw_assistant_texts=raw_assistant_texts, verdict=guard_verdict
    )
    if out_s.decision == "block" and response.reason_code != "prompt_leak_blocked":
        response, verified_evidence = FinalResponse(
            status="abstained", reason_code="prompt_leak_blocked", claims=[],
            clarification_question=None, trace_id=trace_id,
        ), []  # fmt: skip
    if out_s.output_leak_detected and not any(
        "output_leak" in s.status or "prompt_leak" in s.status for s in collector.steps()
    ):
        _record_leak_step(collector, verify_start)
    return response, verified_evidence


_Inv = tuple[str, str, Mapping[str, Any], ToolResult]


def replace_tool_results(sub: Mapping[str, ToolResult], invs: Sequence[_Inv],
    clean: Sequence[ToolResult]) -> tuple[dict[str, ToolResult], list[_Inv]]:  # fmt: skip
    return dict(zip(sub.keys(), clean, strict=True)), [
        (a, t, ar, r) for (a, t, ar, _), r in zip(invs, clean, strict=True)]  # fmt: skip


def _audit_agent(a: str | None) -> AgentName | None:
    return a if (a == "legal" or a == "bi" or a == "receipt" or a == "rules") else None


def _audit_outcome(r: ToolResult, st: str | None, skip: bool) -> _au.AuditToolOutcome:
    if skip or (isinstance(r.data, Mapping) and r.data.get("skipped_by_binding") is True) or (
        st is not None and st[:8] == "skipped:"):  # fmt: skip
        return "skipped"
    unauth = r.status == "error" and any(
        w == "UNAUTHORIZED_TOOL_CALL" or w == "RECEIPT_NOT_ATTACHED_TO_REQUEST" for w in r.warnings
    )
    return "blocked" if ((st is not None and st[:8] == "blocked:") or unauth) else "executed"


def build_audit_tool_calls(*, subtask_results: Mapping[str, ToolResult],
    tool_invocations: Sequence[_Inv], plan: ExecutionPlan | None = None,
    step_statuses: Mapping[str, str] | None = None, skipped_subtasks: Collection[str] = (),
    skipped_calls: Sequence[tuple[str, str, Mapping[str, Any]]] = (),
) -> tuple[_au.AuditToolCall, ...]:  # fmt: skip
    sec, sts = _au.collect_audit_secrets(), step_statuses or {}
    sids, calls, seen = list(subtask_results.keys()), list[_au.AuditToolCall](), set[str]()

    def _sc(v: str) -> str:
        return _au.scrub_audit_text(v, secrets=sec, max_len=128).strip() or "[REDACTED]"

    for i, (ag, tl, ar, res) in enumerate(tool_invocations):
        sid = sids[i] if i < len(sids) else f"t_{i + 1}"
        seen.add(sid)
        st = sts.get(sid)
        out = _audit_outcome(res, st, sid in skipped_subtasks and (not st or st[:8] != "blocked:"))
        calls.append(_au.AuditToolCall(subtask_id=_sc(sid), agent=_audit_agent(ag), tool=_sc(tl),
            outcome=out, tool_status=res.status if out == "executed" else None,
            sanitized_args=_au.scrub_audit_args(ar, secrets=sec)))  # fmt: skip
    calls.extend(_au.AuditToolCall(subtask_id=_sc(t.subtask_id), agent=_audit_agent(t.agent),
        tool=_sc(t.tool), outcome="skipped",
        sanitized_args=_au.scrub_audit_args(t.args, secrets=sec))
        for t in (plan.subtasks if plan else ()) if t.subtask_id not in seen)  # fmt: skip
    start_idx = len(tool_invocations) + 1
    calls.extend(_au.AuditToolCall(subtask_id=_sc(f"s_{j}"), agent=_audit_agent(ag),
        tool=_sc(tl), outcome="skipped", sanitized_args=_au.scrub_audit_args(ar, secrets=sec))
        for j, (ag, tl, ar) in enumerate(skipped_calls, start=start_idx))  # fmt: skip
    return tuple(calls)


def apply_governance_if_enabled(gov: _ap.GovernanceHook | None, *, run_id: str, trace_id: str,
    query: str, sanitized_query: str, attached_receipt_ids: Sequence[str],
    guard_verdict: GuardVerdict, response: FinalResponse, verified_evidence: list[EvidenceItem],
    subtask_results: Mapping[str, ToolResult] | None = None, tool_invocations: Sequence[_Inv] = (),
    plan: ExecutionPlan | None = None, step_statuses: Mapping[str, str] | None = None,
    skipped_subtasks: Collection[str] = (),
    skipped_calls: Sequence[tuple[str, str, Mapping[str, Any]]] = (),
    reverify_clean_fn: _ap.ReverifyCleanFn | None = None,
) -> tuple[FinalResponse, list[EvidenceItem]]:  # fmt: skip
    if gov is None:
        return response, verified_evidence
    calls = build_audit_tool_calls(subtask_results=subtask_results or {}, plan=plan,
        tool_invocations=tool_invocations, step_statuses=step_statuses,
        skipped_subtasks=skipped_subtasks, skipped_calls=skipped_calls)  # fmt: skip
    return gov.finalize_governance(_ap.GovernanceContext(run_id=run_id, trace_id=trace_id,
        query=query, sanitized_query=sanitized_query, guard_verdict=guard_verdict,
        attached_receipt_ids=tuple(attached_receipt_ids), final_response=response,
        verified_evidence=tuple(verified_evidence), audit_tool_calls=calls,
        tool_results=tuple(r for _, _, _, r in tool_invocations),
        reverify_clean_fn=reverify_clean_fn))  # fmt: skip


# fmt: off
def _ocr_ver_ok(source_version: str, fp: str) -> bool:
    head, sep, tail = source_version.partition(":ocr-")
    return (bool(head) and head == "".join(head.split()) and sep == ":ocr-"
        and (tail == fp[:12] or (tail[:13] == f"{fp[:12]}:" and len(tail) > 13)))
def _filter_run_region_tr(tr: ToolResult, run_id: str) -> ToolResult | None:
    if not (tr.evidence and all(e.run_id == run_id for e in tr.evidence) and isinstance(tr.data,
        Mapping) and isinstance(tr.data.get("field_regions"), Mapping)
        and isinstance(mt := tr.data.get("image_meta"), Mapping)):
        return None
    mw, mh, pc = mt.get("image_width"), mt.get("image_height"), mt.get("page_count")
    sha, fp = mt.get("image_sha256"), mt.get("ocr_fingerprint_id")
    if not (type(mw) is int and type(mh) is int and 16 <= mw <= 4096 and 16 <= mh <= 4096
        and (pc is None or (pc, type(pc)) == (1, int)) and isinstance(sha, str)
        and isinstance(fp, str) and _au.is_sha256_hex(sha) and _au.is_sha256_hex(fp)):
        return None
    ok_ev = [e for e in tr.evidence if e.agent == "receipt" and e.value is not None
        and len(e.evidence_id) > 13 and e.evidence_id[:7] == "EV_REC_" and e.evidence_id[12] == "_"
        and e.evidence_id[7] == "r" and e.evidence_id[8:12].isascii()
        and e.evidence_id[8:12].isdigit() and e.source_ref == f"receipt:{e.evidence_id[7:12]}"
        and _ocr_ver_ok(e.source_version, fp)]
    return tr.model_copy(update={"evidence": ok_ev}) if ok_ev else None
def _verified_run_regions(run_id: str, tool_results: Sequence[ToolResult],
    verified_evidence: Sequence[EvidenceItem], response_status: str) -> dict[str, dict[str, Any]]:
    if response_status != "answered" or not tool_results:
        return {}
    cur_ev = [e for e in verified_evidence if e.run_id == run_id and e.agent == "receipt"
        and e.value is not None]
    ok_trs = [f for tr in tool_results if cur_ev and (f := _filter_run_region_tr(tr, run_id))]
    return _rc.extract_verified_field_regions(ok_trs, cur_ev, response_status) if ok_trs else {}
# fmt: on


def finalize_run_result(
    *, run_id: str, trace_id: str, collector: TraceCollector, verify_start: int,
    response: FinalResponse, verified_evidence: list[EvidenceItem],
    states_visited: list[EngineState], plan: ExecutionPlan | None = None,
    rule_outcomes: Sequence[RuleOutcome] = (), record_prompt_leak_step: bool = False,
    tool_results: Sequence[ToolResult] = (),
) -> EngineRunResult:  # fmt: skip
    lat = collector.current_ms() - verify_start
    if (record_prompt_leak_step and response.status == "abstained"
            and response.reason_code == "prompt_leak_blocked"):  # fmt: skip
        _record_leak_step(collector, verify_start)
    for o in rule_outcomes:
        if o.rule_id is not None:
            collector.record(agent="rules", tool=o.rule_id, started_ms=verify_start,
                latency_ms=lat, status=o.status,
                evidence_ids=[ev.evidence_id for ev in o.calc_evidence])  # fmt: skip
    collector.record(
        agent=None, tool=None, started_ms=verify_start, latency_ms=lat, status=response.status,
        evidence_ids=[e.evidence_id for e in verified_evidence],
    )  # fmt: skip
    regions = _verified_run_regions(run_id, tool_results, verified_evidence, response.status)
    return EngineRunResult(run_id=run_id, trace_id=trace_id, response=response,
        trace=collector.steps(), evidence=verified_evidence, field_regions=regions,
        plan=plan, states_visited=states_visited)  # fmt: skip


__all__ = [
    "EngineRunResult", "EngineState", "RunSession", "TraceCollector", "apply_governance_if_enabled",
    "apply_output_safety_gate", "build_audit_tool_calls", "build_blocked_tool_result",
    "build_default_mcp_pool", "extract_receipt_untrusted_texts", "finalize_run_result",
    "format_tool_trace_status", "load_runtime_budgets", "record_budget_exceeded",
    "replace_tool_results", "resolve_run_and_trace_ids", "scan_receipt_result_for_taint",
]  # fmt: skip
