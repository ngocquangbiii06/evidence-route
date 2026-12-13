"""v3.6 W0 line budgets and shared offline contracts."""

import asyncio
import decimal
import os
from pathlib import Path

import pytest

from evidence_route.contracts import ExecutionPlan, LLMMessage
from evidence_route.llm import ReplayCacheMissError, ReplayLLMClient, ReplayStore
from evidence_route.planning.models import DecompositionResult, ExtractedPremises
from evidence_route.shared import json_utils

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "evidence_route"
TOTAL_SRC_LINE_CAP = 26_520
PACKAGE_CAPS = {
    "contracts": 650,
    "shared": 1_150,
    "audit": 380,
    "reconciliation": 320,
    "approval": 555,
    "legal": 5_095,
    "bi": 1_945,
    "receipt": 2_395,
    "rules": 2_295,
    "llm": 1_855,
    "routing": 760,
    "planning": 2_690,
    "orchestrator": 3_715,
    "api": 1_060,
}


def _lines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def test_v36_line_budgets() -> None:
    counts = {path.relative_to(SRC): _lines(path) for path in SRC.rglob("*.py")}
    assert sum(counts.values()) <= TOTAL_SRC_LINE_CAP
    for package, cap in PACKAGE_CAPS.items():
        total = sum(n for path, n in counts.items() if path.parts[0] == package)
        assert 0 < total <= cap, f"{package} has {total} lines (cap {cap})"
    assert counts[Path("mcp_servers/legal.py")] <= 215
    mcp_receipt = counts[Path("mcp_servers/receipt.py")]
    assert mcp_receipt <= 248
    assert mcp_receipt + sum(n for p, n in counts.items() if p.parts[0] == "receipt") <= 2_643
    grade = sum(_lines(p) for p in (ROOT / "eval/grade").rglob("*.py"))
    assert grade + _lines(ROOT / "eval/common/bi_time.py") <= 2_875


def test_offline_replay_error_classification(tmp_path: Path) -> None:
    client = ReplayLLMClient(replay_store=ReplayStore(tmp_path), replay_only=True)
    with pytest.raises(ReplayCacheMissError) as miss:
        asyncio.run(client.complete([LLMMessage(role="user", content="uncached")]))
    assert json_utils.is_replay_miss_error(miss.value)
    assert not json_utils.is_replay_miss_error(ValueError(str(miss.value)))
    assert ReplayCacheMissError is json_utils.ReplayCacheMissError


def test_atomic_write_creates_parents_and_replaces_existing_bytes(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "cache"
    json_utils.atomic_write_bytes(path, b"first")
    assert path.read_bytes() == b"first"
    json_utils.atomic_write_bytes(path, b"\x00\xff")
    assert path.read_bytes() == b"\x00\xff"
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("operation", ["fsync", "replace"])
def test_failed_atomic_write_preserves_original_and_cleans_up(
    operation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "cache"
    path.write_bytes(b"original")

    def fail(*args: object) -> None:
        if operation == "replace":
            staged = Path(str(args[0]))
            assert staged.parent == path.parent and staged.read_bytes() == b"updated"
        raise OSError("write failed")

    monkeypatch.setattr(os, operation, fail)
    with pytest.raises(OSError, match="write failed"):
        json_utils.atomic_write_bytes(path, b"updated")
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_exact_decimal_context_preserves_higher_precision_and_restores_caller() -> None:
    with decimal.localcontext() as outer:
        outer.prec = 5
        with json_utils.exact_decimal_context() as ctx:
            assert ctx.prec == 38
            assert decimal.Decimal("12345678901234567890") + 1 == 12345678901234567891
        assert decimal.getcontext().prec == 5
        with json_utils.exact_decimal_context(50), json_utils.exact_decimal_context() as nested:
            assert nested.prec == 50
        assert decimal.getcontext().prec == 5


def test_exact_decimal_context_isolates_exponent_limits() -> None:
    with decimal.localcontext() as outer:
        outer.Emax = 6
        with json_utils.exact_decimal_context():
            assert decimal.Decimal(9_999_999) + 1 == 10_000_000
        assert decimal.getcontext().Emax == 6


def test_exact_decimal_context_isolates_traps_and_rounding() -> None:
    with decimal.localcontext() as outer:
        outer.traps[decimal.Inexact] = True
        outer.rounding = decimal.ROUND_DOWN
        with json_utils.exact_decimal_context():
            rounded = decimal.Decimal("1.75").quantize(decimal.Decimal("0.1"))
            assert rounded == decimal.Decimal("1.8")
        assert decimal.getcontext().traps[decimal.Inexact]
        assert decimal.getcontext().rounding == decimal.ROUND_DOWN


def test_decomposition_omitted_receipts_defaults_to_false_and_round_trips() -> None:
    plan = ExecutionPlan(intent="inspect")
    result = DecompositionResult(plan=plan, premises=ExtractedPremises())
    assert result.omitted_receipts is False
    overflow = DecompositionResult(plan=plan, premises=result.premises, omitted_receipts=True)
    assert DecompositionResult.model_validate_json(overflow.model_dump_json()).omitted_receipts
