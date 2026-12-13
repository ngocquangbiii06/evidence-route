"""Regression coverage for W1-A evidence integrity and runtime budgets."""

from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from evidence_route import contracts as c
from evidence_route.orchestrator import (
    EngineVariant,
    MCPToolPool,
    OrchestratorEngine,
    SingleAgentRunner,
    runtime,
    verify_and_finalize,
)
from evidence_route.orchestrator.verify_pipeline import _collect_evidence_pool
from evidence_route.planning import DecompositionResult, ExtractedPremises
from evidence_route.receipt.ocr_pipeline import current_call_stage
from evidence_route.rules import RuleOutcome


def _ev(agent: c.AgentName, eid: str, tool: str, ref: str = "source") -> c.EvidenceItem:
    return c.EvidenceItem(
        evidence_id=eid, run_id="run", agent=agent, tool=tool,
        source_ref=ref, source_version="v1", value=Decimal(100), unit="VND",
    )  # fmt: skip


REC = _ev("receipt", "EV_REC_r0001_total", "receipt_get", "receipt:r0001")
BI = _ev("bi", "EV_BI_revenue", "aggregate_metric")
LEGAL = _ev("legal", "EV_RAG_clause", "legal_lookup")


def _accepted(rule: str | None, *items: c.EvidenceItem) -> bool:
    claim = c.Claim(
        claim_id="claim", kind="derived" if rule else "fact", text="grounded", rule_id=rule,
        evidence_ids=list(dict.fromkeys(e.evidence_id for e in items)),
    )  # fmt: skip
    response, _ = verify_and_finalize(
        run_id="run", trace_id="trace", claims=[claim], evidence_pool=items
    )
    return response.status == "answered"


@pytest.mark.parametrize("field", ["source_ref", "source_version", "value"])
def test_evidence_pool_dedup_retains_conflicts(field: str) -> None:
    original = c.ToolResult(status="ok", evidence=[REC])
    repeated = c.ToolResult(status="ok", evidence=[REC.model_copy()])
    assert _accepted(None, *_collect_evidence_pool([original, repeated], []))
    conflict = REC.model_copy(update={field: "other"})
    repeated.evidence.append(conflict)
    assert not _accepted(None, *_collect_evidence_pool([original, repeated], []))


@pytest.mark.parametrize(
    ("rule", "first", "second"),
    [
        ("ewallet_monthly_limit", REC, LEGAL),
        ("dpl_cross_border_penalty_cap", BI, LEGAL),
        ("receipt_to_segment_revenue_ratio", REC, BI),
        ("bank_receipt_reconciliation", REC, BI),
    ],
)
def test_verifier_rule_attribution(
    rule: str, first: c.EvidenceItem, second: c.EvidenceItem
) -> None:
    tool = rule if rule == "bank_receipt_reconciliation" else f"rules.{rule}"
    calc = _ev("rules", "EV_CALC_result", tool)
    premise = calc.model_copy(update={"evidence_id": "EV_CALC_premises", "value": None})
    assert _accepted(rule, first, second, calc, premise)
    assert not _accepted(rule, first, second, premise)
    assert not _accepted(rule, first, calc)
    assert not _accepted(rule, second, calc)
    assert not _accepted(rule, first, second, calc, premise.model_copy(update={"tool": "other"}))
    assert not _accepted(None, first, calc)
    assert not _accepted(
        "unknown", first, second, calc.model_copy(update={"tool": "rules.unknown"})
    )
    tool_result = c.ToolResult(status="ok", evidence=[first, second, calc])
    other = calc.model_copy(update={"source_ref": "other"})
    outcome = RuleOutcome(status="ok", reason_code="test", calc_evidence=[other])
    assert not _accepted(rule, *_collect_evidence_pool([tool_result], [outcome]))


def test_budget_cache_follows_content_and_isolates_mutations(tmp_path: Path) -> None:
    cfg = tmp_path / "custom.yaml"
    cfg.write_text("budgets: {max_tokens_in: 314}", encoding="utf-8")
    with patch.object(yaml, "safe_load", wraps=yaml.safe_load) as parse:
        runtime.load_runtime_budgets(cfg).clear()
        assert runtime.load_runtime_budgets(cfg)["max_tokens_in"] == 314
        cfg.write_text("budgets: {max_tokens_in: 315}", encoding="utf-8")
        assert runtime.load_runtime_budgets(cfg)["max_tokens_in"] == 315
        assert parse.call_count == 2


class _ReceiptLLM:
    def __init__(self, turns: int, tokens_in: int = 1, tokens_out: int = 1) -> None:
        self.turns = turns
        self.usage = c.LLMUsage(tokens_in=tokens_in, tokens_out=tokens_out)
        self.inputs: list[c.LLMMessage] = []
        self.cached_turns: set[int] = set()

    async def complete(
        self, messages: Sequence[c.LLMMessage], *args: Any, **kw: Any
    ) -> c.LLMResponse:
        self.inputs.append(messages[-1])
        call = c.LLMToolCall(id="call", name="receipt_get", arguments={"receipt_id": "r0001"})
        calls = [call] if len(self.inputs) < self.turns else []
        return c.LLMResponse(
            model="test", tool_calls=calls, usage=self.usage,
            cache_hit=len(self.inputs) in self.cached_turns,
        )  # fmt: skip


def _pool(ev: c.EvidenceItem = REC) -> MCPToolPool:
    data = {"receipt_id": "r0001", "total": 100, "seller_name": "Sample Seller"}
    result = c.ToolResult(status="ok", evidence=[ev], data=data)
    return MCPToolPool(invokers={"receipt": lambda *_: result})


@pytest.mark.anyio
@pytest.mark.parametrize("valid", [False, True])
async def test_receipt_subject_checked_before_trace_and_next_turn(valid: bool) -> None:
    llm = _ReceiptLLM(2)
    ev = REC if valid else REC.model_copy(update={"source_ref": "receipt:r0002"})
    result = await SingleAgentRunner(_pool(ev), llm_client=llm).run(
        "Receipt r0001 total", attached_receipt_ids=["r0001"], run_id="run"
    )
    step = next(s for s in result.trace if s.tool == "receipt_get")
    assert step.status == ("ok" if valid else "error")
    assert step.evidence_ids == ([REC.evidence_id] if valid else [])
    message = llm.inputs[1]
    assert message.role == "tool" and "r0002" not in message.content
    assert (REC.evidence_id in message.content) == valid
    assert ("Sample Seller" in message.content) == valid
    assert ("RECEIPT_SUBJECT_MISMATCH" in message.content) != valid


@pytest.mark.anyio
@pytest.mark.parametrize(
    "key,tokens_in,tokens_out,turns,exceeded",
    [
        ("max_llm_calls_per_run", 1, 1, 2, False),
        ("max_llm_calls_per_run", 1, 1, 4, True),
        ("max_tokens_in", 2, 1, 2, False),
        ("max_tokens_in", 2, 1, 4, True),
        ("max_tokens_out", 1, 2, 2, False),
        ("max_tokens_out", 1, 2, 4, True),
        ("max_tokens_in", 3, 1, 2, True),
        ("max_tokens_out", 1, 3, 2, True),
        ("max_tokens_out", 1, 3, 4, True),
    ],
)
async def test_single_agent_cumulative_ceiling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    tokens_in: int,
    tokens_out: int,
    turns: int,
    exceeded: bool,
) -> None:
    cfg = tmp_path / "budgets.yaml"
    limit = 2 if key == "max_llm_calls_per_run" else 4
    cfg.write_text(f"budgets:\n  {key}: {limit}", encoding="utf-8")
    monkeypatch.setattr(runtime, "DEFAULT_AGENTS_CONFIG_PATH", cfg)
    llm = _ReceiptLLM(turns, tokens_in, tokens_out)
    result = await SingleAgentRunner(_pool(), llm_client=llm).run(
        "Receipt r0001 total", attached_receipt_ids=["r0001"], run_id="run"
    )
    assert len(llm.inputs) == 2
    if exceeded:
        assert result.response.status == "abstained" and not result.evidence
        assert result.response.reason_code == "max_steps_exceeded"
    else:
        assert result.response.status == "answered" and result.evidence
    assert sum(s.status == "budget_exceeded" for s in result.trace) == int(exceeded)
    assert sum(s.tool == "receipt_get" for s in result.trace) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("tokens_in,tokens_out", [(1, 1), (2_400, 1), (1, 400), (2_400, 400)])
async def test_single_agent_can_finish_on_fifth_turn(tokens_in: int, tokens_out: int) -> None:
    llm = _ReceiptLLM(5, tokens_in, tokens_out)
    result = await SingleAgentRunner(_pool(), llm_client=llm).run(
        "Receipt r0001 total", attached_receipt_ids=["r0001"], run_id="run"
    )
    assert result.response.status == "answered" and result.evidence
    assert sum(s.status == "llm_turn" for s in result.trace) == 5
    assert not any(s.status == "budget_exceeded" for s in result.trace)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "turns,cached,expected_calls,exceeded",
    [
        (4, {1, 2, 3, 4}, 4, False),
        (5, {1, 2, 3, 4, 5}, 5, False),
        (6, {1, 2, 3, 4, 5, 6}, 5, True),
        (4, {2}, 3, True),
    ],
)
async def test_replay_retains_usage_without_spending_live_tokens(
    turns: int, cached: set[int], expected_calls: int, exceeded: bool
) -> None:
    llm = _ReceiptLLM(turns, tokens_in=6_000, tokens_out=1_000)
    llm.cached_turns = cached
    result = await SingleAgentRunner(_pool(), llm_client=llm).run(
        "Receipt r0001 total", attached_receipt_ids=["r0001"], run_id="run"
    )
    usage = [(s.tokens_in, s.tokens_out) for s in result.trace if s.status == "llm_turn"]
    assert usage == [(6_000, 1_000)] * expected_calls
    assert sum(s.status == "budget_exceeded" for s in result.trace) == int(exceeded)
    assert sum(s.tool == "receipt_get" for s in result.trace) == expected_calls - 1


@pytest.mark.anyio
@pytest.mark.parametrize("variant", ["M", "K"])
async def test_omitted_receipts_block_partial_answers(variant: EngineVariant) -> None:
    task = c.SubTask(
        subtask_id="one", agent="receipt", tool="receipt_get", args={"receipt_id": "r0001"}
    )
    dc = DecompositionResult(
        plan=c.ExecutionPlan(intent="receipt", subtasks=[task]),
        premises=ExtractedPremises(),
        omitted_receipts=True,
    )
    engine = OrchestratorEngine(
        _pool(), variant=variant, router=lambda *_: ["receipt"], decomposer=lambda *_: dc
    )
    result = await engine.run(
        "Receipt totals", attached_receipt_ids=["r0001", "r0002"], run_id="run"
    )
    assert result.response.status == "abstained" and not result.evidence
    assert result.response.reason_code == "max_steps_exceeded"
    assert sum(s.status == "budget_exceeded" for s in result.trace) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("as_server", [False, True])
async def test_sync_handler_times_out_while_blocked_with_stage_context(as_server: bool) -> None:
    release, staged, finished = Event(), Event(), Event()

    def blocking(*_: object) -> c.ToolResult:
        if current_call_stage() is not None:
            staged.set()
        release.wait(2)
        finished.set()
        return c.ToolResult(status="ok")

    pool = (
        MCPToolPool(servers={"legal": SimpleNamespace(call_tool=blocking)})
        if as_server
        else MCPToolPool(invokers={"legal": blocking})
    )
    try:
        result = await pool.call_tool(
            role="legal", agent="legal", tool="legal_lookup", args={}, run_id="run", timeout_ms=250
        )
        assert result.warnings == ["TOOL_TIMEOUT"] and staged.is_set() and not finished.is_set()
        assert current_call_stage() is None
    finally:
        release.set()
