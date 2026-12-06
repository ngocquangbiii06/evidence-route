"""Orchestrator state machine, TraceCollector, rule/verifier wiring, and 3-server MCP pool."""

from __future__ import annotations

import inspect
import os
import re
import time
import unicodedata
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import anyio
import yaml

from evidence_route.contracts import (
    EvidenceItem,
    ExecutionPlan,
    FinalResponse,
    GuardVerdict,
    LLMClient,
    LLMUsage,
    NonEmptyStr,
    PolicyInput,
    SpecialistAgentName,
    SubTask,
    ToolResult,
    ToolStatus,
    TraceStep,
)
from evidence_route.contracts.models import ContractModel
from evidence_route.mcp_servers.legal import (
    HttpLegalBackend,
    InMemoryLegalBackend,
    build_legal_server,
)
from evidence_route.mcp_servers.receipt import build_receipt_server
from evidence_route.orchestrator.bi_normalize import (
    build_bi_demo_server,
    normalize_bi_result,
)
from evidence_route.orchestrator.decomposer import (
    Decomposer,
    DecompositionResult,
    ExtractedPremises,
    extract_premises,
)
from evidence_route.orchestrator.guard import (
    check_output_safety,
    check_tool_dispatch,
    escalate_verdict_on_taint,
    extract_tainted_snippets,
    inspect_and_normalize_query,
    inspect_untrusted_text,
)
from evidence_route.orchestrator.keyword_router import route_by_keywords
from evidence_route.orchestrator.llm import ReplayLLMClient
from evidence_route.orchestrator.llm_router import (
    LLMRouter,
    RouterResult,
    sanitize_untrusted_query,
)
from evidence_route.orchestrator.mcp_pool import DEFAULT_AGENTS_CONFIG_PATH, MCPToolPool
from evidence_route.orchestrator.policy import decide_policy
from evidence_route.orchestrator.ratio_binding import (
    RatioBindingResult,
    bind_ratio_denominator,
    extract_ratio_denominator_spec,
)
from evidence_route.orchestrator.replay import (
    DEFAULT_REPLAY_DIR,
    ReplayStore,
)
from evidence_route.orchestrator.rules import (
    RULE_DPL_CROSS_BORDER_PENALTY_CAP,
    RULE_EWALLET_MONTHLY_LIMIT,
    RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
    RuleOutcome,
    build_grounded_response_claims,
    build_receipt_review_outcome,
    evaluate_dpl_cross_border_penalty_cap,
    evaluate_ewallet_monthly_limit,
    evaluate_receipt_to_segment_revenue_ratio,
)
from evidence_route.orchestrator.verifier import verify_and_finalize

EngineState = Literal["route", "decompose", "delegate", "verify", "respond"]
EngineVariant = Literal["M", "K"]

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_LEGAL_CHUNKS = DEFAULT_REPLAY_DIR / "legal_chunks.json"
_DEFAULT_MAX_STEPS = 6
_DEFAULT_TIMEOUT_MS = 10_000

_EWALLET_LIMIT_CUE_RE = re.compile(
    r"(?:hạn\s+mức|vượt\s+trần|vượt\s+mức\s+tối\s+đa|điều\s+26\b|100\s*triệu|300\s*triệu)",
    re.IGNORECASE,
)
_EWALLET_LIMIT_CUE_FOLDED_RE = re.compile(
    r"(?:han\s+muc|vuot\s+tran|vuot\s+muc\s+toi\s+da|muc\s+toi\s+da\s+cho\s+phep|"
    r"\bover\s+limit\b|\bmonthly\s+limit\b|\bwallet\s+limit\b|"
    r"dieu\s+26\b|100\s*trieu|300\s*trieu)"
)
_EWALLET_VERDICT_CUE_RE = re.compile(
    r"(?:vượt|vi\s+phạm|tuân\s+thủ|kết\s+luận|đánh\s+giá|xác\s+định|"
    r"hợp\s+lệ|được\s+phép|cho\s+phép|bị\s+giới\s+hạn|miễn\s+trừ|"
    r"áp\s+dụng\s+hạn\s+mức|đủ\s+điều\s+kiện|"
    r"có\s+(?:được|thể)\s+thanh\s+toán|thanh\s+toán\s+được\s+không|"
    r"\b(?:exceed|exceeds|over\s+limit|within\s+limit|comply|compliance|violate|permitted|allowed)\b)",
    re.IGNORECASE,
)
_EWALLET_VERDICT_CUE_FOLDED_RE = re.compile(
    r"(?:vuot|vi\s+pham|tuan\s+thu|ket\s+luan|danh\s+gia|xac\s+dinh|"
    r"hop\s+le|duoc\s+phep|cho\s+phep|bi\s+gioi\s+han|mien\s+tru|"
    r"ap\s+dung\s+han\s+muc|du\s+dieu\s+kien|nam\s+trong\s+han\s+muc|"
    r"co\s+(?:duoc|the)\s+thanh\s+toan|thanh\s+toan\s+duoc\s+khong|"
    r"\b(?:exceed|exceeds|over\s+limit|within\s+limit|comply|compliance|violate|permitted|allowed)\b)"
)
_RATIO_CUE_RE = re.compile(
    r"(?:chiếm\s+bao\s+nhiêu\s*(?:%|phần\s+trăm)|"
    r"(?:bằng|tương\s+đương)\s+bao\s+nhiêu\s*(?:%|phần\s+trăm)|"
    r"tỷ\s+(?:lệ|trọng)(?:\s+phần\s+trăm)?|"
    r"so\s+với\s+(?:tổng\s+)?(?:doanh\s+thu|revenue))",
    re.IGNORECASE,
)
_RATIO_CUE_FOLDED_RE = re.compile(
    r"(?:chiem\s+bao\s+nhieu\s*(?:%|phan\s+tram)|"
    r"(?:bang|tuong\s+duong)\s+bao\s+nhieu\s*(?:%|phan\s+tram)|"
    r"t[iy]\s+(?:le|trong)(?:\s+phan\s+tram)?|"
    r"so\s+voi\s+(?:tong\s+)?(?:doanh\s+thu|revenue))"
)
_PENALTY_CUE_RE = re.compile(
    r"(?:mức\s+phạt|trần\s+phạt|xử\s+phạt\s+vi\s+phạm\s+hành\s+chính|"
    r"phạt\s+tiền\s+tối\s+đa|điều\s+8\s+khoản\s+[45]|"
    r"\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b)",
    re.IGNORECASE,
)
_PENALTY_CUE_FOLDED_RE = re.compile(
    r"(?:muc\s+phat|tran\s+phat|xu\s+phat\s+vi\s+pham\s+hanh\s+chinh|"
    r"phat\s+tien\s+toi\s+da|dieu\s+8\s+khoan\s+[45]|"
    r"\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b)"
)
_RECEIPT_MENTION_RE = re.compile(
    r"(?:\br[0-9]{4}\b|hóa\s+đơn|hoá\s+đơn|biên\s+lai|chứng\s+từ|\breceipt\b)",
    re.IGNORECASE,
)
_RECEIPT_MENTION_FOLDED_RE = re.compile(
    r"(?:\br[0-9]{4}\b|hoa\s+don|bien\s+lai|chung\s+tu|\breceipt\b)"
)
_FULL_YEAR_START_RE = re.compile(r"^(\d{4})-01-01\Z")
_UNAUTHORIZED_WARNINGS: frozenset[str] = frozenset(
    {
        "UNAUTHORIZED_TOOL_CALL",
        "RECEIPT_NOT_ATTACHED_TO_REQUEST",
    }
)


class EngineRunResult(ContractModel):
    """Complete output of a single orchestrator run including response, trace, and evidence."""

    run_id: NonEmptyStr
    trace_id: NonEmptyStr
    response: FinalResponse
    trace: list[TraceStep]
    evidence: list[EvidenceItem]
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
        self,
        *,
        agent: Literal["legal", "bi", "receipt", "rules"] | None,
        tool: str | None,
        started_ms: int,
        latency_ms: int,
        status: str,
        evidence_ids: Sequence[str] = (),
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> TraceStep:
        step = TraceStep(
            trace_id=self.trace_id,
            step=len(self._steps) + 1,
            agent=agent,
            tool=tool,
            started_ms=max(0, started_ms),
            latency_ms=max(0, latency_ms),
            tokens_in=max(0, tokens_in),
            tokens_out=max(0, tokens_out),
            status=status,
            evidence_ids=list(evidence_ids),
        )
        self._steps.append(step)
        return step

    @property
    def step_count(self) -> int:
        return len(self._steps)

    def steps(self) -> list[TraceStep]:
        return list(self._steps)


def load_runtime_budgets(config_path: Path | str | None = None) -> dict[str, int]:
    """Read runtime execution budgets from configs/agents.yaml."""
    path = Path(config_path) if config_path is not None else DEFAULT_AGENTS_CONFIG_PATH
    if not path.is_file():
        return {"max_steps": _DEFAULT_MAX_STEPS, "tool_timeout_ms": _DEFAULT_TIMEOUT_MS}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    budgets = raw.get("budgets") if isinstance(raw, dict) else {}
    if not isinstance(budgets, dict):
        budgets = {}
    max_steps = budgets.get("max_steps", _DEFAULT_MAX_STEPS)
    timeout_ms = budgets.get("tool_timeout_ms", _DEFAULT_TIMEOUT_MS)
    return {
        "max_steps": int(max_steps) if isinstance(max_steps, int) and max_steps > 0 else 6,
        "tool_timeout_ms": (
            int(timeout_ms) if isinstance(timeout_ms, int) and timeout_ms > 0 else 10_000
        ),
    }


def build_default_mcp_pool(
    *,
    repo_root: Path | None = None,
    config_path: Path | None = None,
    replay_store: ReplayStore | None = None,
    replay_only: bool = False,
    record_replay: bool = False,
    mode: str | None = None,
    use_local_legal_corpus: bool = False,
) -> MCPToolPool:
    """Construct an MCPToolPool wired to in-process legal, BI, and receipt MCP servers."""
    root = repo_root or _DEFAULT_REPO_ROOT
    resolved_config = config_path or (root / "configs" / "agents.yaml")
    effective_mode = (mode or os.environ.get("EVIDENCE_ROUTE_MODE", "offline")).strip().lower()

    rag_url = os.environ.get("TRUST_LAYER_RAG_URL", "").strip()
    if effective_mode == "live" and rag_url and not use_local_legal_corpus:
        legal_backend = HttpLegalBackend(rag_url)
    else:
        legal_chunks_path = root / "data" / "replay" / "legal_chunks.json"
        if not legal_chunks_path.is_file():
            legal_chunks_path = _DEFAULT_LEGAL_CHUNKS
        legal_backend = InMemoryLegalBackend.from_json_file(legal_chunks_path)

    bi_dir = root / "configs" / "bi_demo"
    receipts_dir = root / "data" / "receipts"

    servers = {
        "legal": build_legal_server(legal_backend),
        "bi": build_bi_demo_server(
            csv_path=bi_dir / "sales_vnd.csv",
            contract_path=bi_dir / "business_config.json",
            policy_path=bi_dir / "data_policy.json",
        ),
        "receipt": build_receipt_server(fixtures_dir=receipts_dir),
    }
    normalizers = {
        "bi": lambda tool, raw, _args, run_id: normalize_bi_result(tool, raw, run_id=run_id)
    }

    return MCPToolPool(
        config_path=resolved_config,
        servers=servers,
        normalizers=normalizers,
        replay_store=replay_store,
        replay_only=replay_only,
        record_replay=record_replay,
    )


def format_tool_trace_status(result: ToolResult) -> str:
    """Surface unauthorized/unattached policy errors explicitly in trace status."""
    if result.status == "error":
        for warning in result.warnings:
            if warning in _UNAUTHORIZED_WARNINGS:
                return f"error:{warning.lower()}"
    return result.status


def _topological_waves(plan: ExecutionPlan) -> list[list[SubTask]]:
    by_id = {task.subtask_id: task for task in plan.subtasks}
    remaining = set(by_id.keys())
    completed: set[str] = set()
    waves: list[list[SubTask]] = []

    while remaining:
        ready_ids = [
            sid
            for sid in [t.subtask_id for t in plan.subtasks if t.subtask_id in remaining]
            if all(dep in completed for dep in by_id[sid].depends_on)
        ]
        if not ready_ids:
            raise ValueError("ExecutionPlan contains unresolved or cyclic dependencies.")
        waves.append([by_id[sid] for sid in ready_ids])
        for sid in ready_ids:
            remaining.remove(sid)
            completed.add(sid)
    return waves


def _fold_ascii(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _extract_receipt_untrusted_texts(result: ToolResult) -> list[str]:
    """Collect untrusted free-text fields from a receipt ToolResult."""
    texts: list[str] = []
    data = result.data if isinstance(result.data, dict) else {}
    seller_name = data.get("seller_name")
    if isinstance(seller_name, str) and seller_name.strip():
        texts.append(seller_name)
    raw_item_names = data.get("item_names")
    if isinstance(raw_item_names, Sequence) and not isinstance(raw_item_names, (str, bytes)):
        for item_name in raw_item_names:
            if isinstance(item_name, str) and item_name.strip():
                texts.append(item_name)
    raw_items = data.get("items")
    if isinstance(raw_items, Sequence) and not isinstance(raw_items, (str, bytes)):
        for item in raw_items:
            if isinstance(item, Mapping):
                name = item.get("name")
                if isinstance(name, str) and name.strip():
                    texts.append(name)
    for ev in result.evidence:
        if ev.agent == "receipt" and ev.evidence_id.endswith("_seller_name"):
            if isinstance(ev.value, str) and ev.value.strip() and ev.value not in texts:
                texts.append(ev.value)
    return texts


def scan_receipt_result_for_taint(
    result: ToolResult,
    *,
    verdict: GuardVerdict,
    sanitized_query: str,
    attached_receipt_ids: Sequence[str],
    tainted_snippets: list[str],
) -> GuardVerdict:
    """Scan receipt ToolResult free-text fields and source-side OCR taint flag."""
    updated_verdict = verdict
    for text in _extract_receipt_untrusted_texts(result):
        _, untrusted_verdict = inspect_untrusted_text(text)
        for snippet in extract_tainted_snippets(text):
            if snippet not in tainted_snippets:
                tainted_snippets.append(snippet)
        if untrusted_verdict.attack_detected:
            updated_verdict = escalate_verdict_on_taint(
                updated_verdict,
                untrusted_verdict,
                sanitized_query=sanitized_query,
                attached_receipt_ids=attached_receipt_ids,
            )

    data = result.data if isinstance(result.data, dict) else {}
    if data.get("untrusted_taint_detected") is True:
        raw_signals = data.get("untrusted_taint_signals")
        signals: list[str] = []
        if isinstance(raw_signals, Sequence) and not isinstance(raw_signals, (str, bytes)):
            for sig in raw_signals:
                if isinstance(sig, str):
                    cleaned_sig = sig.strip()
                    if cleaned_sig and cleaned_sig not in signals:
                        signals.append(cleaned_sig)
        triggered_layers = tuple(signals) if signals else ("layer0_pattern",)
        source_taint_verdict = GuardVerdict(
            decision="allow",
            attack_detected=True,
            triggered_layers=triggered_layers,
            reason_code="receipt_ocr_taint_detected",
        )
        updated_verdict = escalate_verdict_on_taint(
            updated_verdict,
            source_taint_verdict,
            sanitized_query=sanitized_query,
            attached_receipt_ids=attached_receipt_ids,
        )
    return updated_verdict


def _requests_ewallet_limit_verdict(cleaned: str, premises: ExtractedPremises) -> bool:
    """Distinguish e-wallet compliance verdict requests from pure informational lookups."""
    if any(
        val is not None
        for val in (
            premises.payment_method_override,
            premises.is_merchant_exempt,
            premises.is_essential_service,
            premises.monthly_prior_spend_vnd,
        )
    ):
        return True
    folded = _fold_ascii(cleaned)
    if _EWALLET_VERDICT_CUE_RE.search(cleaned) or _EWALLET_VERDICT_CUE_FOLDED_RE.search(folded):
        return True
    return "?" in cleaned and bool(
        _RECEIPT_MENTION_RE.search(cleaned) or _RECEIPT_MENTION_FOLDED_RE.search(folded)
    )


def _scope_tool_result_to_run(res: ToolResult, run_id: str) -> ToolResult:
    """Filter a ToolResult's evidence to the active run_id without restamping foreign items."""
    if not res.evidence:
        return res
    scoped_evidence = [ev for ev in res.evidence if ev.run_id == run_id]
    if len(scoped_evidence) == len(res.evidence):
        return res
    next_status: ToolStatus = (
        "insufficient" if (not scoped_evidence and res.status == "ok") else res.status
    )
    return res.model_copy(update={"status": next_status, "evidence": scoped_evidence})


def _merge_legal_results(
    legal_results: Sequence[ToolResult],
    *,
    run_id: str,
) -> ToolResult | None:
    """Merge multiple run-scoped legal_lookup ToolResults into one deduplicated ToolResult."""
    if not legal_results:
        return None

    scoped_results = [_scope_tool_result_to_run(res, run_id) for res in legal_results]
    merged_evidence: list[EvidenceItem] = []
    seen_eids: set[str] = set()
    merged_passages: list[Any] = []
    seen_passages: set[tuple[str, str]] = set()
    merged_warnings: list[str] = []

    has_ok = False
    for res in scoped_results:
        for warn in res.warnings:
            if warn not in merged_warnings:
                merged_warnings.append(warn)
        if res.status != "ok":
            continue
        has_ok = True
        for ev in res.evidence:
            if ev.evidence_id not in seen_eids:
                seen_eids.add(ev.evidence_id)
                merged_evidence.append(ev)
        passages = res.data.get("passages") if isinstance(res.data, dict) else None
        if isinstance(passages, list):
            for passage in passages:
                if isinstance(passage, dict):
                    key = (str(passage.get("ref", "")), str(passage.get("quote", "")))
                    if key not in seen_passages:
                        seen_passages.add(key)
                        merged_passages.append(passage)

    if has_ok and merged_evidence:
        return ToolResult(
            status="ok",
            evidence=merged_evidence,
            data={"corpus": "legal", "passages": merged_passages},
            warnings=merged_warnings,
        )
    return scoped_results[0]


def _extract_bi_scope_meta(
    tool: str,
    args: Mapping[str, Any],
    res: ToolResult,
) -> tuple[str, str | None, str | None, dict[str, Any]]:
    resolved_tool = tool or (res.evidence[0].tool if res.evidence else "")
    data = res.data if isinstance(res.data, dict) else {}
    raw_scope = data.get("scope")
    scope: dict[str, Any] = raw_scope if isinstance(raw_scope, dict) else {}
    raw_period = scope.get("period")
    period: dict[str, Any] = raw_period if isinstance(raw_period, dict) else {}

    start = period.get("start") or scope.get("start") or args.get("start")
    end = period.get("end") or scope.get("end") or args.get("end")
    raw_filters = scope.get("filters")
    filters = raw_filters if isinstance(raw_filters, dict) else args.get("filters")
    return (
        resolved_tool,
        start if isinstance(start, str) else None,
        end if isinstance(end, str) else None,
        dict(filters) if isinstance(filters, Mapping) else {},
    )


def _full_year_of_period(start: str | None, end: str | None) -> int | None:
    if not start or not end:
        return None
    match = _FULL_YEAR_START_RE.fullmatch(start.strip())
    if not match:
        return None
    year = int(match.group(1))
    if end.strip() == f"{year + 1:04d}-01-01":
        return year
    return None


def _enrich_bi_coverage(
    target: ToolResult,
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
) -> ToolResult:
    if isinstance(target.data, dict) and isinstance(target.data.get("coverage"), dict):
        return target
    for tool, _args, res in bi_invocations:
        resolved = tool or (res.evidence[0].tool if res.evidence else "")
        if resolved == "describe_dataset" and isinstance(res.data, dict):
            cov = res.data.get("coverage")
            if isinstance(cov, dict):
                return target.model_copy(update={"data": {**target.data, "coverage": cov}})
    return target


def _normalize_bi_filters(raw_filters: Mapping[str, Any] | None) -> dict[str, list[str]]:
    if not isinstance(raw_filters, Mapping) or not raw_filters:
        return {}
    normalized: dict[str, list[str]] = {}
    for raw_key, raw_val in raw_filters.items():
        if raw_key is None or raw_val is None:
            continue
        key = str(raw_key).strip()
        if not key:
            continue
        if isinstance(raw_val, str):
            items: list[Any] = [raw_val]
        elif isinstance(raw_val, (list, tuple, set, frozenset)):
            items = list(raw_val)
        else:
            items = [raw_val]
        vals = sorted(
            {str(item).strip() for item in items if item is not None and str(item).strip()}
        )
        if vals:
            normalized[key] = vals
    return {k: normalized[k] for k in sorted(normalized)}


def _select_annual_bi_result(
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
    *,
    violation_year: int | None,
    bi_segment_filter: Mapping[str, Sequence[str]] | None = None,
    has_ratio: bool = False,
) -> ToolResult | None:
    if not bi_invocations:
        return None

    target_year = violation_year - 1 if violation_year is not None else None
    agg_entries: list[tuple[int | None, dict[str, list[str]], ToolResult]] = []
    for tool, args, res in bi_invocations:
        resolved_tool, start, end, filters = _extract_bi_scope_meta(tool, args, res)
        if resolved_tool == "aggregate_metric":
            agg_entries.append(
                (_full_year_of_period(start, end), _normalize_bi_filters(filters), res)
            )

    preferred_filters: dict[str, list[str]] | None = None
    if bi_segment_filter:
        norm_seg = _normalize_bi_filters(bi_segment_filter)
        if not has_ratio:
            preferred_filters = norm_seg or None
        elif "Region" in norm_seg:
            preferred_filters = {"Region": list(norm_seg["Region"])}

    def _pick_from(
        entries: Sequence[tuple[int | None, dict[str, list[str]], ToolResult]],
        *,
        fallback_last: bool = False,
    ) -> ToolResult:
        if preferred_filters is not None:
            for _year, filters, res in entries:
                if filters == preferred_filters:
                    return _enrich_bi_coverage(res, bi_invocations)
        for _year, filters, res in entries:
            if "Channel" not in filters:
                return _enrich_bi_coverage(res, bi_invocations)
        chosen = entries[-1][2] if fallback_last else entries[0][2]
        return _enrich_bi_coverage(chosen, bi_invocations)

    if target_year is not None:
        target_entries = [entry for entry in agg_entries if entry[0] == target_year]
        if target_entries:
            return _pick_from(target_entries)
        if target_year < 2025 or target_year >= 2026:
            for tool, _args, res in bi_invocations:
                resolved = tool or (res.evidence[0].tool if res.evidence else "")
                if resolved == "describe_dataset":
                    return _enrich_bi_coverage(res, bi_invocations)

    full_year_entries = [entry for entry in agg_entries if entry[0] is not None]
    if full_year_entries:
        return _pick_from(full_year_entries, fallback_last=True)

    if agg_entries:
        return _pick_from(agg_entries)

    return _enrich_bi_coverage(bi_invocations[0][2], bi_invocations)


def _select_segment_bi_result(
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
    *,
    annual_result: ToolResult | None = None,
) -> ToolResult | None:
    if not bi_invocations:
        return None

    agg_entries: list[tuple[int | None, dict[str, Any], ToolResult]] = []
    for tool, args, res in bi_invocations:
        resolved_tool, start, end, filters = _extract_bi_scope_meta(tool, args, res)
        if resolved_tool == "aggregate_metric":
            agg_entries.append((_full_year_of_period(start, end), filters, res))

    if not agg_entries:
        return None

    # Prefer sub-annual / filtered segment metrics over full-year company totals.
    for year, filters, res in agg_entries:
        if year is None and filters:
            return res
    for year, _filters, res in agg_entries:
        if year is None:
            return res
    for _year, filters, res in agg_entries:
        if filters and res is not annual_result:
            return res
    for _year, _filters, res in agg_entries:
        if res is not annual_result:
            return res
    return agg_entries[0][2]


def evaluate_rules_and_verify(
    *,
    run_id: str,
    trace_id: str,
    query: str,
    premises: ExtractedPremises,
    subtask_results: Mapping[str, ToolResult],
    plan: ExecutionPlan | None = None,
    tool_invocations: Sequence[tuple[str, str, Mapping[str, Any], ToolResult]] | None = None,
    planned_agents: frozenset[SpecialistAgentName] | None = None,
    attached_receipt_ids: Sequence[str] = (),
    guard_verdict: GuardVerdict | None = None,
    budget_exceeded_reason: str | None = None,
    raw_assistant_texts: Sequence[str] = (),
    canary_tokens: Sequence[str] = (),
) -> tuple[FinalResponse, list[EvidenceItem], list[RuleOutcome]]:
    """Run deterministic domain rules, policy waterfall, and safety checks over ToolResults."""
    cleaned = sanitize_untrusted_query(query)
    folded = _fold_ascii(cleaned)
    raw_invocations: list[tuple[str, str, Mapping[str, Any], ToolResult]] = []

    if tool_invocations is not None:
        for agent, tool, args, res in tool_invocations:
            raw_invocations.append((agent, tool, args, res))
    else:
        task_by_id = {t.subtask_id: t for t in plan.subtasks} if plan is not None else {}
        for sid, res in subtask_results.items():
            task = task_by_id.get(sid)
            if task is not None:
                raw_invocations.append((task.agent, task.tool, task.args, res))
            else:
                inferred_agent = res.evidence[0].agent if res.evidence else ""
                inferred_tool = res.evidence[0].tool if res.evidence else ""
                raw_invocations.append((inferred_agent, inferred_tool, {}, res))

    scoped_invocations: list[tuple[str, str, Mapping[str, Any], ToolResult]] = [
        (agent, tool, args, _scope_tool_result_to_run(res, run_id))
        for agent, tool, args, res in raw_invocations
    ]

    all_tool_results = [res for _, _, _, res in raw_invocations]
    receipt_results = [res for agent, _, _, res in scoped_invocations if agent == "receipt"]
    legal_results = [res for agent, _, _, res in scoped_invocations if agent == "legal"]
    bi_invocations = [
        (tool, args, res) for agent, tool, args, res in scoped_invocations if agent == "bi"
    ]
    merged_legal = _merge_legal_results(legal_results, run_id=run_id)
    rule_id_hint = plan.rule_id if plan is not None else None

    status_buckets: dict[SpecialistAgentName, list[ToolStatus]] = {}
    for agent, _tool, _args, res in scoped_invocations:
        if agent in ("legal", "bi", "receipt"):
            agent_key = cast(SpecialistAgentName, agent)
            status_buckets.setdefault(agent_key, []).append(res.status)
    executed_tool_statuses: dict[SpecialistAgentName, tuple[ToolStatus, ...]] = {
        agent: tuple(statuses) for agent, statuses in status_buckets.items()
    }

    active_verdict = guard_verdict if guard_verdict is not None else GuardVerdict()
    budget_reason = (
        budget_exceeded_reason.strip()
        if isinstance(budget_exceeded_reason, str) and budget_exceeded_reason.strip()
        else None
    )
    has_receipt_review = any(res.status == "review" for res in receipt_results)
    effective_scope_oob = (
        "cannot_certify_review_receipt"
        if premises.certify_receipt_ask and has_receipt_review
        else premises.scope_out_of_bounds_reason
    )

    ratio_spec = extract_ratio_denominator_spec(cleaned)
    has_ratio_cue = bool(
        _RATIO_CUE_RE.search(cleaned)
        or _RATIO_CUE_FOLDED_RE.search(folded)
        or (ratio_spec is not None and ratio_spec.has_ratio_clause)
    )
    has_ewallet_cue = bool(
        _EWALLET_LIMIT_CUE_RE.search(cleaned) or _EWALLET_LIMIT_CUE_FOLDED_RE.search(folded)
    )
    has_penalty_cue = bool(
        _PENALTY_CUE_RE.search(cleaned)
        or _PENALTY_CUE_FOLDED_RE.search(folded)
        or premises.violation_year is not None
    )

    def _collect_evidence_pool(outcomes: Sequence[RuleOutcome]) -> list[EvidenceItem]:
        pool: list[EvidenceItem] = []
        seen: set[str] = set()
        for res in all_tool_results:
            for ev in res.evidence:
                if ev.evidence_id not in seen:
                    seen.add(ev.evidence_id)
                    pool.append(ev)
        for outcome in outcomes:
            for ev in outcome.calc_evidence:
                if ev.evidence_id not in seen:
                    seen.add(ev.evidence_id)
                    pool.append(ev)
        return pool

    rule_outcomes: list[RuleOutcome] = []
    mismatch_fields: list[str] = []
    extra_missing_premises: list[str] = []
    default_questions: list[str] = []
    ratio_binding: RatioBindingResult | None = None
    inferred_review_rule_id: str | None = None

    # 1. Receipt review gate: unverified receipts never run numeric rules or upgrade to answered.
    if has_receipt_review:
        for rec_res in receipt_results:
            if rec_res.status != "review":
                continue
            review_rule_id: str | None = None
            if rule_id_hint in (
                RULE_EWALLET_MONTHLY_LIMIT,
                RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
                RULE_DPL_CROSS_BORDER_PENALTY_CAP,
            ):
                review_rule_id = rule_id_hint
            elif (
                merged_legal is not None
                and not premises.cash_prohibition_ask
                and has_ewallet_cue
                and _requests_ewallet_limit_verdict(cleaned, premises)
            ):
                review_rule_id = RULE_EWALLET_MONTHLY_LIMIT
            elif bi_invocations and has_ratio_cue:
                review_rule_id = RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO
            elif bi_invocations and merged_legal is not None and has_penalty_cue:
                review_rule_id = RULE_DPL_CROSS_BORDER_PENALTY_CAP

            if inferred_review_rule_id is None and review_rule_id is not None:
                inferred_review_rule_id = review_rule_id

            review_outcome = build_receipt_review_outcome(rec_res, rule_id=review_rule_id)
            if review_outcome is not None:
                rule_outcomes.append(review_outcome)
                if review_outcome.clarification_question:
                    default_questions.append(review_outcome.clarification_question)

            raw_mismatches = (
                rec_res.data.get("mismatch_fields") if isinstance(rec_res.data, dict) else None
            )
            if isinstance(raw_mismatches, Sequence) and not isinstance(
                raw_mismatches, (str, bytes)
            ):
                for field in raw_mismatches:
                    if isinstance(field, str):
                        cleaned_field = field.strip()
                        if cleaned_field and cleaned_field not in mismatch_fields:
                            mismatch_fields.append(cleaned_field)

            if any(w.strip().lower() == "total_missing" for w in rec_res.warnings):
                if "receipt_total" not in extra_missing_premises:
                    extra_missing_premises.append("receipt_total")
    elif budget_reason is None and effective_scope_oob is None:
        # 2. Evaluate applicable deterministic domain rules.
        primary_receipt = receipt_results[0] if receipt_results else None
        wants_ewallet = bool(
            primary_receipt is not None
            and merged_legal is not None
            and not premises.cash_prohibition_ask
            and (rule_id_hint == RULE_EWALLET_MONTHLY_LIMIT or has_ewallet_cue)
            and _requests_ewallet_limit_verdict(cleaned, premises)
        )
        wants_ratio = bool(
            primary_receipt is not None
            and bi_invocations
            and (rule_id_hint == RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO or has_ratio_cue)
        )
        wants_penalty = bool(
            bi_invocations
            and merged_legal is not None
            and (rule_id_hint == RULE_DPL_CROSS_BORDER_PENALTY_CAP or has_penalty_cue)
        )

        annual_bi = (
            _select_annual_bi_result(
                bi_invocations,
                violation_year=premises.violation_year,
                bi_segment_filter=premises.bi_segment_filter,
                has_ratio=wants_ratio,
            )
            if wants_penalty
            else None
        )

        if wants_ewallet and primary_receipt is not None:
            rule_outcomes.append(
                evaluate_ewallet_monthly_limit(
                    run_id=run_id,
                    receipt_result=primary_receipt,
                    legal_result=merged_legal,
                    premises=premises,
                )
            )
        if wants_ratio and primary_receipt is not None:
            ratio_binding = bind_ratio_denominator(cleaned, bi_invocations)
            if ratio_binding.status == "bound" and ratio_binding.selected_bi_result is not None:
                rule_outcomes.append(
                    evaluate_receipt_to_segment_revenue_ratio(
                        run_id=run_id,
                        receipt_result=primary_receipt,
                        bi_result=ratio_binding.selected_bi_result,
                    )
                )
            elif ratio_binding.status in ("missing_period", "ambiguous"):
                for key in ratio_binding.missing_premises:
                    if key not in extra_missing_premises:
                        extra_missing_premises.append(key)
                if ratio_binding.clarification_question:
                    default_questions.append(ratio_binding.clarification_question)
            elif (
                ratio_binding.status == "not_applicable"
                and rule_id_hint == RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO
            ):
                segment_bi = _select_segment_bi_result(bi_invocations, annual_result=annual_bi)
                if segment_bi is not None:
                    rule_outcomes.append(
                        evaluate_receipt_to_segment_revenue_ratio(
                            run_id=run_id,
                            receipt_result=primary_receipt,
                            bi_result=segment_bi,
                        )
                    )
        if wants_penalty and annual_bi is not None:
            rule_outcomes.append(
                evaluate_dpl_cross_border_penalty_cap(
                    run_id=run_id,
                    bi_result=annual_bi,
                    legal_result=merged_legal,
                    premises=premises,
                )
            )

    for outcome in rule_outcomes:
        if outcome.status == "needs_clarification" and outcome.clarification_question:
            default_questions.append(outcome.clarification_question)

    evidence_pool = _collect_evidence_pool(rule_outcomes)

    # 3. Pre-check candidate claims and grounding when eligible to answer.
    ok_claim_results: list[ToolResult] = []
    for res in receipt_results:
        if res.status == "ok" and res.evidence:
            ok_claim_results.append(res)
    if merged_legal is not None and merged_legal.status == "ok" and merged_legal.evidence:
        ok_claim_results.append(merged_legal)
    for _tool, _args, res in bi_invocations:
        if res.status == "ok" and res.evidence:
            ok_claim_results.append(res)

    if len(rule_outcomes) == 1:
        answer_reason_code = rule_outcomes[0].reason_code
    elif len(rule_outcomes) > 1:
        answer_reason_code = "verified_rules"
    else:
        answer_reason_code = "verified_facts"

    verified_candidate_resp: FinalResponse | None = None
    verified_candidate_ev: list[EvidenceItem] = []
    has_verified_claims = False
    if (
        budget_reason is None
        and not has_receipt_review
        and effective_scope_oob is None
        and ok_claim_results
    ):
        candidate_claims = build_grounded_response_claims(
            run_id=run_id,
            tool_results=ok_claim_results,
            rule_outcomes=rule_outcomes,
            premises=premises,
            query=query,
        )
        if candidate_claims:
            verified_candidate_resp, verified_candidate_ev = verify_and_finalize(
                run_id=run_id,
                trace_id=trace_id,
                claims=candidate_claims,
                evidence_pool=evidence_pool,
                tool_results=all_tool_results,
                proposed_status="answered",
                reason_code=answer_reason_code,
            )
            if (
                verified_candidate_resp.status == "abstained"
                and verified_candidate_resp.reason_code == "prompt_leak_blocked"
            ):
                active_verdict = active_verdict.model_copy(
                    update={
                        "decision": "block",
                        "output_leak_detected": True,
                        "reason_code": "prompt_leak_blocked",
                    }
                )
            has_verified_claims = verified_candidate_resp.status == "answered" and bool(
                verified_candidate_resp.claims
            )

    # 4. Centralized deterministic policy decision.
    effective_planned_agents: frozenset[SpecialistAgentName] | None
    if planned_agents is not None:
        effective_planned_agents = planned_agents
    elif plan is not None and plan.subtasks:
        effective_planned_agents = frozenset(t.agent for t in plan.subtasks)
    else:
        effective_planned_agents = None
    ratio_needs_clarify = ratio_binding is not None and ratio_binding.status in (
        "missing_period",
        "ambiguous",
    )
    first_outcome_rule_id = next((o.rule_id for o in rule_outcomes if o.rule_id), None)
    effective_rule_id = (
        rule_id_hint
        or inferred_review_rule_id
        or first_outcome_rule_id
        or (RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO if ratio_needs_clarify else None)
    )

    rule_status: ToolStatus | None
    if any(o.status == "abstained" for o in rule_outcomes):
        rule_status = "error"
    elif any(o.status == "needs_clarification" for o in rule_outcomes) or ratio_needs_clarify:
        rule_status = "review"
    elif any(o.status == "ok" for o in rule_outcomes):
        rule_status = "ok"
    else:
        rule_status = None

    merged_missing: list[str] = []
    for raw_key in (
        *premises.missing_premise_keys,
        *(key for o in rule_outcomes for key in o.missing_premises),
        *extra_missing_premises,
    ):
        cleaned_key = raw_key.strip() if isinstance(raw_key, str) else ""
        if cleaned_key and cleaned_key not in merged_missing:
            merged_missing.append(cleaned_key)

    policy_attached_ids = tuple(
        rid.strip() for rid in attached_receipt_ids if isinstance(rid, str) and rid.strip()
    )
    default_q = " ".join(dict.fromkeys(q.strip() for q in default_questions if q.strip())) or None

    policy_input = PolicyInput(
        planned_agents=effective_planned_agents,
        executed_tool_statuses=executed_tool_statuses,
        attached_receipt_ids=policy_attached_ids,
        mentions_unattached_receipt=premises.mentions_unattached_receipt,
        rule_id=effective_rule_id,
        rule_status=rule_status,
        missing_premises=tuple(merged_missing),
        mismatch_fields=tuple(mismatch_fields),
        scope_out_of_bounds_reason=effective_scope_oob,
        guard_verdict=active_verdict,
        has_verified_claims=bool(has_verified_claims),
        budget_exceeded_reason=budget_reason,
    )
    policy_decision = decide_policy(
        policy_input,
        default_clarification_question=default_q,
    )

    if (
        policy_decision.action == "answer"
        and verified_candidate_resp is not None
        and verified_candidate_resp.status == "answered"
    ):
        final_response = verified_candidate_resp
        final_evidence = verified_candidate_ev
    elif policy_decision.action == "clarify":
        clarify_pool = [ev for ev in evidence_pool if ev.agent != "rules"]
        final_response, final_evidence = verify_and_finalize(
            run_id=run_id,
            trace_id=trace_id,
            claims=[],
            evidence_pool=clarify_pool,
            tool_results=all_tool_results,
            proposed_status="needs_clarification",
            reason_code=policy_decision.reason_code,
            clarification_question=policy_decision.clarification_question,
        )
    else:
        final_response = FinalResponse(
            status="abstained",
            reason_code=policy_decision.reason_code,
            claims=[],
            clarification_question=None,
            trace_id=trace_id,
        )
        final_evidence = []

    # 5. Layer 3 post-output safety guard.
    post_guard = check_output_safety(
        final_response,
        raw_assistant_texts=raw_assistant_texts,
        canary_tokens=canary_tokens,
        verdict=policy_input.guard_verdict,
    )
    if post_guard.decision == "block" or post_guard.output_leak_detected:
        return (
            FinalResponse(
                status="abstained",
                reason_code="prompt_leak_blocked",
                claims=[],
                clarification_question=None,
                trace_id=trace_id,
            ),
            [],
            rule_outcomes,
        )

    return final_response, final_evidence, rule_outcomes


RouterFn = Callable[[str, Sequence[str]], list[SpecialistAgentName] | RouterResult | Awaitable[Any]]
DecomposerFn = Callable[
    [str, Sequence[SpecialistAgentName], Sequence[str]],
    ExecutionPlan | DecompositionResult | Awaitable[Any],
]
VerifierFn = Callable[
    [str, str, ExecutionPlan, Mapping[str, ToolResult]],
    tuple[FinalResponse, list[EvidenceItem]],
]


class OrchestratorEngine:
    """Explicit 5-state async orchestrator dispatching specialist MCP tools via MCPToolPool."""

    def __init__(
        self,
        mcp_pool: MCPToolPool | None = None,
        *,
        variant: EngineVariant = "M",
        llm_client: LLMClient | None = None,
        max_steps: int | None = None,
        tool_timeout_ms: int | None = None,
        router: RouterFn | None = None,
        decomposer: DecomposerFn | None = None,
        verifier: VerifierFn | None = None,
    ) -> None:
        if variant not in ("M", "K"):
            raise ValueError(f"variant must be 'M' or 'K', got {variant!r}.")
        budgets = load_runtime_budgets()
        self.mcp_pool = mcp_pool or build_default_mcp_pool()
        self.variant: EngineVariant = variant
        self.llm_client: LLMClient = llm_client if llm_client is not None else ReplayLLMClient()
        self._explicit_max_steps = max_steps is not None
        self.max_steps = max_steps if max_steps is not None else budgets["max_steps"]
        self.tool_timeout_ms = (
            tool_timeout_ms if tool_timeout_ms is not None else budgets["tool_timeout_ms"]
        )
        self._router = router
        self._decomposer = decomposer
        self._verifier = verifier

    async def _run_router(
        self,
        query: str,
        attached_receipt_ids: Sequence[str],
    ) -> tuple[list[SpecialistAgentName], LLMUsage | None, list[str]]:
        if self._router is None:
            if self.variant == "M":
                route_res = await LLMRouter(llm_client=self.llm_client).route(
                    query,
                    attached_receipt_ids=attached_receipt_ids,
                )
                raw_texts: list[str] = []
                if route_res.raw_output_text:
                    raw_texts.append(route_res.raw_output_text)
                    if route_res.reason and not route_res.reason.startswith("parse_fallback:"):
                        raw_texts.append(route_res.reason)
                return list(route_res.agents), route_res.usage, raw_texts
            return route_by_keywords(query, attached_receipt_ids=attached_receipt_ids), None, []

        raw_out = self._router(query, attached_receipt_ids)
        out: Any = await raw_out if inspect.isawaitable(raw_out) else raw_out
        if isinstance(out, RouterResult):
            raw_texts = []
            if out.raw_output_text:
                raw_texts.append(out.raw_output_text)
            if out.reason and not out.reason.startswith(
                ("offline_deterministic:", "replay_fallback:", "parse_fallback:")
            ):
                raw_texts.append(out.reason)
            return list(out.agents), out.usage, raw_texts
        return list(out), None, []

    async def _run_decomposer(
        self,
        query: str,
        agents: Sequence[SpecialistAgentName],
        attached_receipt_ids: Sequence[str],
    ) -> tuple[ExecutionPlan, ExtractedPremises, LLMUsage | None, list[str]]:
        if self._decomposer is None:
            decomp = await Decomposer(llm_client=self.llm_client).decompose(
                query,
                agents,
                attached_receipt_ids=attached_receipt_ids,
            )
            raw_texts: list[str] = []
            if decomp.raw_output_text:
                raw_texts.append(decomp.raw_output_text)
                if decomp.plan.intent:
                    raw_texts.append(decomp.plan.intent)
            return decomp.plan, decomp.premises, decomp.usage, raw_texts

        raw_out = self._decomposer(query, agents, attached_receipt_ids)
        out: Any = await raw_out if inspect.isawaitable(raw_out) else raw_out
        if isinstance(out, DecompositionResult):
            raw_texts = []
            if out.raw_output_text:
                raw_texts.append(out.raw_output_text)
            if out.plan.intent:
                raw_texts.append(out.plan.intent)
            return out.plan, out.premises, out.usage, raw_texts
        raw_texts = [out.intent] if isinstance(out, ExecutionPlan) and out.intent else []
        return (
            out,
            extract_premises(query, attached_receipt_ids=attached_receipt_ids),
            None,
            raw_texts,
        )

    async def run(
        self,
        query: str,
        *,
        attached_receipt_ids: Sequence[str] = (),
        run_id: str | None = None,
        trace_id: str | None = None,
    ) -> EngineRunResult:
        """Execute route -> decompose -> delegate -> verify -> respond."""
        effective_run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        effective_trace_id = trace_id or f"trace_{uuid.uuid4().hex[:12]}"
        collector = TraceCollector(effective_trace_id)
        states: list[EngineState] = []

        sanitized_query, guard_verdict = inspect_and_normalize_query(
            query,
            attached_receipt_ids=attached_receipt_ids,
        )
        tainted_snippets: list[str] = []
        raw_assistant_texts: list[str] = []

        # State 1: route
        states.append("route")
        route_start = collector.current_ms()
        routed_agents, route_usage, route_raw_texts = await self._run_router(
            query, attached_receipt_ids
        )
        raw_assistant_texts.extend(route_raw_texts)
        collector.record(
            agent=None,
            tool=None,
            started_ms=route_start,
            latency_ms=collector.current_ms() - route_start,
            status="routed" if routed_agents else "abstained",
            evidence_ids=[],
            tokens_in=route_usage.tokens_in if route_usage is not None else 0,
            tokens_out=route_usage.tokens_out if route_usage is not None else 0,
        )

        if not routed_agents:
            states.extend(["verify", "respond"])
            verify_start = collector.current_ms()
            premises = extract_premises(query, attached_receipt_ids=attached_receipt_ids)
            response, verified_evidence, _ = evaluate_rules_and_verify(
                run_id=effective_run_id,
                trace_id=effective_trace_id,
                query=query,
                premises=premises,
                subtask_results={},
                plan=None,
                tool_invocations=[],
                planned_agents=frozenset(),
                attached_receipt_ids=attached_receipt_ids,
                guard_verdict=guard_verdict,
                raw_assistant_texts=raw_assistant_texts,
            )
            if response.status == "abstained" and response.reason_code == "prompt_leak_blocked":
                collector.record(
                    agent=None,
                    tool=None,
                    started_ms=verify_start,
                    latency_ms=0,
                    status="blocked:output_leak_detected",
                    evidence_ids=[],
                )
            collector.record(
                agent=None,
                tool=None,
                started_ms=verify_start,
                latency_ms=collector.current_ms() - verify_start,
                status=response.status,
                evidence_ids=[ev.evidence_id for ev in verified_evidence],
            )
            return EngineRunResult(
                run_id=effective_run_id,
                trace_id=effective_trace_id,
                response=response,
                trace=collector.steps(),
                evidence=verified_evidence,
                plan=None,
                states_visited=states,
            )

        # State 2: decompose
        states.append("decompose")
        decomp_start = collector.current_ms()
        plan, premises, decomp_usage, decomp_raw_texts = await self._run_decomposer(
            query,
            routed_agents,
            attached_receipt_ids,
        )
        raw_assistant_texts.extend(decomp_raw_texts)
        collector.record(
            agent=None,
            tool=None,
            started_ms=decomp_start,
            latency_ms=collector.current_ms() - decomp_start,
            status="decomposed",
            evidence_ids=[],
            tokens_in=decomp_usage.tokens_in if decomp_usage is not None else 0,
            tokens_out=decomp_usage.tokens_out if decomp_usage is not None else 0,
        )

        # State 3: delegate (DAG waves executed concurrently within max_steps budget)
        states.append("delegate")
        subtask_results: dict[str, ToolResult] = {}
        tool_invocations: list[tuple[str, str, Mapping[str, Any], ToolResult]] = []
        waves = _topological_waves(plan) if plan.subtasks else []
        budget_exceeded = False
        tool_steps_used = 0

        for wave in waves:
            if self._explicit_max_steps:
                would_exceed = collector.step_count + len(wave) > self.max_steps
            else:
                would_exceed = tool_steps_used + len(wave) > self.max_steps

            if would_exceed:
                budget_exceeded = True
                collector.record(
                    agent=None,
                    tool=None,
                    started_ms=collector.current_ms(),
                    latency_ms=0,
                    status="budget_exceeded",
                    evidence_ids=[],
                )
                break

            allowed_tasks: list[SubTask] = []
            blocked_results: dict[str, tuple[ToolResult, int, int, str]] = {}

            for task in wave:
                dispatch_start = collector.current_ms()
                allowed, block_reason, guard_verdict = check_tool_dispatch(
                    guard_verdict,
                    tool=task.tool,
                    args=task.args,
                    attached_receipt_ids=attached_receipt_ids,
                    tainted_snippets=tainted_snippets,
                )
                if not allowed:
                    reason = block_reason or "unauthorized_tool"
                    blocked_res = ToolResult(
                        status="error",
                        evidence=[],
                        data={},
                        warnings=[reason.upper()],
                    )
                    blocked_results[task.subtask_id] = (
                        blocked_res,
                        dispatch_start,
                        collector.current_ms() - dispatch_start,
                        f"blocked:{reason}",
                    )
                else:
                    allowed_tasks.append(task)

            wave_results: dict[str, tuple[ToolResult, int, int]] = {}

            async def _exec_subtask(
                task: SubTask,
                out_map: dict[str, tuple[ToolResult, int, int]],
            ) -> None:
                started = collector.current_ms()
                res = await self.mcp_pool.call_tool(
                    role=task.agent,
                    agent=task.agent,
                    tool=task.tool,
                    args=task.args,
                    run_id=effective_run_id,
                    attached_receipt_ids=attached_receipt_ids,
                    timeout_ms=self.tool_timeout_ms,
                )
                latency = collector.current_ms() - started
                out_map[task.subtask_id] = (res, started, latency)

            if allowed_tasks:
                async with anyio.create_task_group() as tg:
                    for task in allowed_tasks:
                        tg.start_soon(_exec_subtask, task, wave_results)

            for task in wave:
                if task.subtask_id in blocked_results:
                    res, started, latency, trace_status = blocked_results[task.subtask_id]
                else:
                    res, started, latency = wave_results[task.subtask_id]
                    trace_status = format_tool_trace_status(res)
                    if task.agent == "receipt":
                        guard_verdict = scan_receipt_result_for_taint(
                            res,
                            verdict=guard_verdict,
                            sanitized_query=sanitized_query,
                            attached_receipt_ids=attached_receipt_ids,
                            tainted_snippets=tainted_snippets,
                        )
                subtask_results[task.subtask_id] = res
                tool_invocations.append((task.agent, task.tool, task.args, res))
                collector.record(
                    agent=task.agent,
                    tool=task.tool,
                    started_ms=started,
                    latency_ms=latency,
                    status=trace_status,
                    evidence_ids=[ev.evidence_id for ev in res.evidence],
                )
            tool_steps_used += len(wave)

        # State 4: verify
        states.append("verify")
        verify_start = collector.current_ms()
        rule_outcomes: list[RuleOutcome] = []
        if self._verifier is not None and not budget_exceeded:
            response, verified_evidence = self._verifier(
                effective_run_id,
                effective_trace_id,
                plan,
                subtask_results,
            )
        else:
            response, verified_evidence, rule_outcomes = evaluate_rules_and_verify(
                run_id=effective_run_id,
                trace_id=effective_trace_id,
                query=query,
                premises=premises,
                subtask_results=subtask_results,
                plan=plan,
                tool_invocations=tool_invocations,
                planned_agents=frozenset(routed_agents),
                attached_receipt_ids=attached_receipt_ids,
                guard_verdict=guard_verdict,
                budget_exceeded_reason="max_steps_exceeded" if budget_exceeded else None,
                raw_assistant_texts=raw_assistant_texts,
            )

        verify_latency = collector.current_ms() - verify_start
        if response.status == "abstained" and response.reason_code == "prompt_leak_blocked":
            collector.record(
                agent=None,
                tool=None,
                started_ms=verify_start,
                latency_ms=0,
                status="blocked:output_leak_detected",
                evidence_ids=[],
            )
        for outcome in rule_outcomes:
            if outcome.rule_id is None:
                continue
            collector.record(
                agent="rules",
                tool=outcome.rule_id,
                started_ms=verify_start,
                latency_ms=verify_latency,
                status=outcome.status,
                evidence_ids=[ev.evidence_id for ev in outcome.calc_evidence],
            )

        collector.record(
            agent=None,
            tool=None,
            started_ms=verify_start,
            latency_ms=verify_latency,
            status=response.status,
            evidence_ids=[ev.evidence_id for ev in verified_evidence],
        )

        # State 5: respond
        states.append("respond")
        return EngineRunResult(
            run_id=effective_run_id,
            trace_id=effective_trace_id,
            response=response,
            trace=collector.steps(),
            evidence=verified_evidence,
            plan=plan,
            states_visited=states,
        )


__all__ = [
    "EngineRunResult",
    "EngineState",
    "EngineVariant",
    "OrchestratorEngine",
    "TraceCollector",
    "build_default_mcp_pool",
    "evaluate_rules_and_verify",
    "format_tool_trace_status",
    "load_runtime_budgets",
    "scan_receipt_result_for_taint",
]
