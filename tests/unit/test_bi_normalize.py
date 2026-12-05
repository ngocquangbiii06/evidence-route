"""Unit tests for BI MCP server integration and EvidenceRoute BI normalization."""

from __future__ import annotations

import asyncio
import json
import re
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import mcp
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import MCPError

from evidence_route.contracts import EVIDENCE_ID_PATTERN, ToolResult
from evidence_route.orchestrator.bi_normalize import (
    BI_ALLOWED_TOOLS,
    BI_SOURCE_VERSION,
    build_bi_demo_server,
    call_bi_tool,
    extract_mcp_payload,
    normalize_bi_result,
)

_EVIDENCE_RE = re.compile(EVIDENCE_ID_PATTERN)
_RUN_ID = "run_bi_test_001"


def _assert_valid_bi_evidence(result: ToolResult) -> None:
    seen_ids: set[str] = set()
    for item in result.evidence:
        assert item.agent == "bi"
        assert item.run_id == _RUN_ID
        assert item.evidence_id.startswith("EV_BI_")
        assert _EVIDENCE_RE.fullmatch(item.evidence_id), f"Invalid ID: {item.evidence_id}"
        suffix = item.evidence_id[len("EV_BI_") :]
        assert 4 <= len(suffix) <= 64
        assert item.evidence_id not in seen_ids, f"Duplicate ID: {item.evidence_id}"
        seen_ids.add(item.evidence_id)
        assert item.source_version.strip()

    restored = ToolResult.model_validate_json(result.model_dump_json())
    assert restored == result


def test_constants_match_contract_and_pinned_sha() -> None:
    assert BI_ALLOWED_TOOLS == (
        "describe_dataset",
        "aggregate_metric",
        "compare_periods",
        "breakdown_change",
    )
    assert BI_SOURCE_VERSION == "e8044a8bcdcffd1d5d4fa8e0ab42400515727afc"


def test_real_mcp_describe_dataset() -> None:
    async def _run() -> ToolResult:
        async with mcp.Client(build_bi_demo_server()) as client:
            return await call_bi_tool(client, "describe_dataset", {}, run_id=_RUN_ID)

    result = asyncio.run(_run())
    assert result.status == "ok"
    assert result.warnings == []
    _assert_valid_bi_evidence(result)

    assert len(result.evidence) == 1
    ev = result.evidence[0]
    dataset_hash = result.data["dataset_hash"]
    assert ev.evidence_id == f"EV_BI_desc_{dataset_hash[:16]}"
    assert ev.tool == "describe_dataset"
    assert ev.value == Decimal("42")
    assert ev.unit == "rows"
    assert ev.source_ref == "contract:evidence_route_bi_demo"
    assert ev.source_version == dataset_hash

    assert result.data["row_count"] == 42
    assert result.data["metrics"][0]["id"] == "Revenue"
    assert result.data["metrics"][0]["unit"] == "VND"
    assert result.data["coverage"] == {"start": "2025-01-01", "end": "2026-04-01"}
    assert result.data["coverage_confirmed"] is True


def test_real_mcp_aggregate_metric_2025_full_year() -> None:
    async def _run() -> ToolResult:
        async with mcp.Client(build_bi_demo_server()) as client:
            return await call_bi_tool(
                client,
                "aggregate_metric",
                {"metric_id": "Revenue", "start": "2025-01-01", "end": "2026-01-01"},
                run_id=_RUN_ID,
            )

    result = asyncio.run(_run())
    assert result.status == "ok"
    assert result.warnings == []
    _assert_valid_bi_evidence(result)

    assert len(result.evidence) == 1
    ev = result.evidence[0]
    assert ev.tool == "aggregate_metric"
    assert ev.value == Decimal("84000000000")
    assert ev.unit == "VND"
    assert ev.source_version == result.data["dataset_hash"]
    scope_ref = json.loads(ev.source_ref)
    assert scope_ref["metric_id"] == "Revenue"
    assert scope_ref["period"] == {"start": "2025-01-01", "end": "2026-01-01"}


def test_real_mcp_aggregate_metric_known_zero() -> None:
    async def _run() -> ToolResult:
        async with mcp.Client(build_bi_demo_server()) as client:
            return await call_bi_tool(
                client,
                "aggregate_metric",
                {
                    "metric_id": "Revenue",
                    "start": "2026-02-01",
                    "end": "2026-03-01",
                    "filters": {"Region": ["Central"], "Channel": ["Card"]},
                },
                run_id=_RUN_ID,
            )

    result = asyncio.run(_run())
    assert result.status == "ok"
    assert result.warnings == []
    _assert_valid_bi_evidence(result)

    assert result.data["data"]["status"] == "known_zero"
    assert result.data["data"]["coverage_confirmed"] is True
    assert len(result.evidence) == 1
    assert result.evidence[0].value == Decimal("0")
    assert result.evidence[0].unit == "VND"


def test_real_mcp_aggregate_metric_out_of_coverage() -> None:
    async def _run() -> ToolResult:
        async with mcp.Client(build_bi_demo_server()) as client:
            return await call_bi_tool(
                client,
                "aggregate_metric",
                {"metric_id": "Revenue", "start": "2024-01-01", "end": "2024-02-01"},
                run_id=_RUN_ID,
            )

    result = asyncio.run(_run())
    assert result.status == "insufficient"
    assert "COVERAGE_UNKNOWN" in result.warnings
    _assert_valid_bi_evidence(result)

    assert len(result.evidence) == 1
    assert result.evidence[0].value is None
    assert result.evidence[0].unit == "VND"


def test_real_mcp_compare_periods_feb_vs_jan_2026() -> None:
    async def _run() -> ToolResult:
        async with mcp.Client(build_bi_demo_server()) as client:
            return await call_bi_tool(
                client,
                "compare_periods",
                {
                    "metric_id": "Revenue",
                    "previous_start": "2026-01-01",
                    "previous_end": "2026-02-01",
                    "current_start": "2026-02-01",
                    "current_end": "2026-03-01",
                },
                run_id=_RUN_ID,
            )

    result = asyncio.run(_run())
    assert result.status == "ok"
    assert "PERIOD_LENGTHS_DIFFER" in result.warnings
    _assert_valid_bi_evidence(result)

    assert len(result.evidence) == 4
    by_suffix = {ev.evidence_id.rsplit("_", 1)[1]: ev for ev in result.evidence}
    assert set(by_suffix) == {"prev", "curr", "delta", "growth"}
    assert by_suffix["prev"].value == Decimal("8000000000")
    assert by_suffix["prev"].unit == "VND"
    assert by_suffix["curr"].value == Decimal("7200000000")
    assert by_suffix["curr"].unit == "VND"
    assert by_suffix["delta"].value == Decimal("-800000000")
    assert by_suffix["delta"].unit == "VND"
    assert by_suffix["growth"].value == Decimal("-10")
    assert by_suffix["growth"].unit == "percent"


def test_real_mcp_compare_periods_zero_baseline_and_out_of_coverage() -> None:
    async def _run() -> tuple[ToolResult, ToolResult]:
        async with mcp.Client(build_bi_demo_server()) as client:
            zero_base = await call_bi_tool(
                client,
                "compare_periods",
                {
                    "metric_id": "Revenue",
                    "previous_start": "2026-02-01",
                    "previous_end": "2026-03-01",
                    "current_start": "2026-03-01",
                    "current_end": "2026-04-01",
                    "filters": {"Region": ["Central"], "Channel": ["Card"]},
                },
                run_id=_RUN_ID,
            )
            out_of_cov = await call_bi_tool(
                client,
                "compare_periods",
                {
                    "metric_id": "Revenue",
                    "previous_start": "2024-01-01",
                    "previous_end": "2024-02-01",
                    "current_start": "2026-01-01",
                    "current_end": "2026-02-01",
                },
                run_id=_RUN_ID,
            )
            return zero_base, out_of_cov

    zero_base, out_of_cov = asyncio.run(_run())
    assert zero_base.status == "ok"
    _assert_valid_bi_evidence(zero_base)
    assert len(zero_base.evidence) == 3
    assert all(not ev.evidence_id.endswith("_growth") for ev in zero_base.evidence)
    assert zero_base.evidence[0].value == Decimal("0")
    assert zero_base.evidence[1].value == Decimal("760000000")
    assert zero_base.evidence[2].value == Decimal("760000000")

    assert out_of_cov.status == "insufficient"
    assert "COVERAGE_UNKNOWN" in out_of_cov.warnings
    _assert_valid_bi_evidence(out_of_cov)
    assert len(out_of_cov.evidence) == 3
    assert out_of_cov.evidence[2].value is None


def test_real_mcp_breakdown_change_mar_vs_feb_2026_by_channel() -> None:
    async def _run() -> ToolResult:
        async with mcp.Client(build_bi_demo_server()) as client:
            return await call_bi_tool(
                client,
                "breakdown_change",
                {
                    "metric_id": "Revenue",
                    "dimension": "Channel",
                    "previous_start": "2026-02-01",
                    "previous_end": "2026-03-01",
                    "current_start": "2026-03-01",
                    "current_end": "2026-04-01",
                },
                run_id=_RUN_ID,
            )

    result = asyncio.run(_run())
    assert result.status == "ok"
    assert result.data["data"]["numerical_validation"] == "passed"
    _assert_valid_bi_evidence(result)

    # 2 overall (_delta, _growth) + 3 channels * 2 (_delta, _contrib) = 8 items
    assert len(result.evidence) == 8

    overall_delta = next(ev for ev in result.evidence if ev.source_ref.endswith("#overall.delta"))
    overall_growth = next(
        ev for ev in result.evidence if ev.source_ref.endswith("#overall.growth_pct")
    )
    assert overall_delta.evidence_id.endswith("_delta")
    assert overall_delta.value == Decimal("1800000000")
    assert overall_delta.unit == "VND"
    assert overall_growth.evidence_id.endswith("_growth")
    assert overall_growth.value == Decimal("25")
    assert overall_growth.unit == "percent"

    group_deltas: dict[str, Decimal] = {}
    group_contribs: dict[str, Decimal] = {}
    for ev in result.evidence:
        if "#group:Channel=" not in ev.source_ref:
            continue
        channel_and_field = ev.source_ref.split("#group:Channel=", 1)[1]
        channel, field = channel_and_field.split(".", 1)
        assert "_grp_" in ev.evidence_id
        if field == "delta":
            assert ev.evidence_id.endswith("_delta")
            assert ev.unit == "VND"
            assert isinstance(ev.value, Decimal)
            group_deltas[channel] = ev.value
        elif field == "net_contribution_pct":
            assert ev.evidence_id.endswith("_contrib")
            assert ev.unit == "percent"
            assert isinstance(ev.value, Decimal)
            group_contribs[channel] = ev.value

    assert group_deltas == {
        "EWallet": Decimal("900000000"),
        "BankTransfer": Decimal("540000000"),
        "Card": Decimal("360000000"),
    }
    assert sum(group_deltas.values()) == overall_delta.value
    assert group_contribs == {
        "EWallet": Decimal("50"),
        "BankTransfer": Decimal("30"),
        "Card": Decimal("20"),
    }
    assert sum(group_contribs.values()) == Decimal("100")


def test_real_mcp_breakdown_change_zero_delta_and_out_of_coverage() -> None:
    async def _run() -> tuple[ToolResult, ToolResult]:
        async with mcp.Client(build_bi_demo_server()) as client:
            zero_delta = await call_bi_tool(
                client,
                "breakdown_change",
                {
                    "metric_id": "Revenue",
                    "dimension": "Product",
                    "previous_start": "2026-01-01",
                    "previous_end": "2026-02-01",
                    "current_start": "2026-02-01",
                    "current_end": "2026-03-01",
                    "filters": {"Region": ["Central"], "Channel": ["BankTransfer"]},
                },
                run_id=_RUN_ID,
            )
            out_of_cov = await call_bi_tool(
                client,
                "breakdown_change",
                {
                    "metric_id": "Revenue",
                    "dimension": "Region",
                    "previous_start": "2024-01-01",
                    "previous_end": "2024-02-01",
                    "current_start": "2026-01-01",
                    "current_end": "2026-02-01",
                },
                run_id=_RUN_ID,
            )
            return zero_delta, out_of_cov

    zero_delta, out_of_cov = asyncio.run(_run())
    assert zero_delta.status == "ok"
    _assert_valid_bi_evidence(zero_delta)
    assert all(not ev.evidence_id.endswith("_contrib") for ev in zero_delta.evidence)
    assert zero_delta.evidence[0].value == Decimal("0")

    assert out_of_cov.status == "insufficient"
    assert "COVERAGE_UNKNOWN" in out_of_cov.warnings
    _assert_valid_bi_evidence(out_of_cov)
    assert out_of_cov.evidence[0].value is None
    assert all(not ev.evidence_id.endswith("_growth") for ev in out_of_cov.evidence)
    assert all(not ev.evidence_id.endswith("_contrib") for ev in out_of_cov.evidence)


def test_real_mcp_disallowed_tool_and_invalid_metric_or_dimension() -> None:
    async def _run() -> tuple[ToolResult, ToolResult, ToolResult]:
        async with mcp.Client(build_bi_demo_server()) as client:
            disallowed = await call_bi_tool(
                client, "execute_sql", {"sql": "SELECT 1"}, run_id=_RUN_ID
            )
            bad_metric = await call_bi_tool(
                client,
                "aggregate_metric",
                {"metric_id": "Profit", "start": "2025-01-01", "end": "2026-01-01"},
                run_id=_RUN_ID,
            )
            bad_dim = await call_bi_tool(
                client,
                "breakdown_change",
                {
                    "metric_id": "Revenue",
                    "dimension": "SecretColumn",
                    "previous_start": "2026-01-01",
                    "previous_end": "2026-02-01",
                    "current_start": "2026-02-01",
                    "current_end": "2026-03-01",
                },
                run_id=_RUN_ID,
            )
            return disallowed, bad_metric, bad_dim

    disallowed, bad_metric, bad_dim = asyncio.run(_run())
    assert disallowed.status == "error"
    assert disallowed.evidence == []
    assert "UNKNOWN_BI_TOOL:execute_sql" in disallowed.warnings

    assert bad_metric.status == "error"
    assert bad_metric.evidence == []
    assert any("METRIC_NOT_APPROVED" in w for w in bad_metric.warnings)

    assert bad_dim.status == "error"
    assert bad_dim.evidence == []
    assert any("DIMENSION_NOT_APPROVED" in w for w in bad_dim.warnings)


def test_normalize_unknown_tool_and_source_version_fallback() -> None:
    unknown = normalize_bi_result("unknown_tool", {}, run_id=_RUN_ID)
    assert unknown.status == "error"
    assert unknown.warnings == ["UNKNOWN_BI_TOOL:unknown_tool"]

    desc = normalize_bi_result(
        "describe_dataset",
        {"contract_id": "demo", "row_count": 10},
        run_id=_RUN_ID,
    )
    assert desc.status == "ok"
    _assert_valid_bi_evidence(desc)
    assert desc.evidence[0].source_version == BI_SOURCE_VERSION
    assert desc.evidence[0].evidence_id == f"EV_BI_desc_{BI_SOURCE_VERSION[:16]}"

    no_valid = normalize_bi_result(
        "aggregate_metric",
        {
            "scope": {"metric_id": "Revenue", "unit": "VND", "scale": 0},
            "data": {
                "amount_minor": None,
                "status": "no_valid_values",
                "coverage_confirmed": True,
            },
            "warnings": [],
            "evidence_id": "EV_abcd1234",
        },
        run_id=_RUN_ID,
    )
    assert no_valid.status == "insufficient"
    assert "no_valid_values" in no_valid.warnings
    _assert_valid_bi_evidence(no_valid)
    assert no_valid.evidence[0].source_version == BI_SOURCE_VERSION
    assert no_valid.evidence[0].evidence_id == "EV_BI_abcd1234"


def test_normalize_breakdown_long_labels_unicode_and_null_stay_within_64_chars() -> None:
    raw_payload: dict[str, Any] = {
        "dataset_hash": "0123456789abcdef" * 4,
        "scope": {
            "metric_id": "Revenue",
            "unit": "VND",
            "scale": 0,
            "dimension": "Region",
        },
        "data": {
            "overall": {
                "previous": {"amount_minor": 100, "coverage_confirmed": True},
                "current": {"amount_minor": 200, "coverage_confirmed": True},
                "delta_minor": 100,
                "growth_pct": "100",
            },
            "groups": [
                {
                    "label": "Thành phố Hồ Chí Minh — Kênh Thanh Toán Ví Điện Tử Mở Rộng 2026!",
                    "delta_minor": 60,
                    "net_contribution_pct": "60",
                },
                {
                    "label": None,
                    "delta_minor": 40,
                    "net_contribution_pct": "40",
                },
            ],
        },
        "warnings": [],
        "evidence_id": "EV_" + ("a1b2c3d4" * 10),  # 80 chars raw suffix
    }
    result = normalize_bi_result("breakdown_change", raw_payload, run_id=_RUN_ID)
    assert result.status == "ok"
    _assert_valid_bi_evidence(result)
    assert len(result.evidence) == 6
    assert any("_grp_1_null_delta" in ev.evidence_id for ev in result.evidence)
    assert any("_grp_1_null_contrib" in ev.evidence_id for ev in result.evidence)


def test_extract_mcp_payload_variants_and_errors() -> None:
    assert extract_mcp_payload(
        SimpleNamespace(isError=False, structuredContent={"k": 1}, content=[])
    ) == {"k": 1}
    assert extract_mcp_payload(
        SimpleNamespace(
            is_error=False,
            structured_content=None,
            content=[SimpleNamespace(text='{"k": 2}')],
        )
    ) == {"k": 2}

    with pytest.raises(ToolError, match="boom"):
        extract_mcp_payload(
            SimpleNamespace(
                isError=True,
                structuredContent=None,
                content=[SimpleNamespace(text="boom")],
            )
        )

    with pytest.raises(json.JSONDecodeError):
        extract_mcp_payload(
            SimpleNamespace(
                is_error=False,
                structured_content=None,
                content=[SimpleNamespace(text="{bad json")],
            )
        )

    with pytest.raises(ValueError, match="JSON object"):
        extract_mcp_payload(
            SimpleNamespace(
                is_error=False,
                structured_content=None,
                content=[SimpleNamespace(text="[1, 2, 3]")],
            )
        )


def test_call_bi_tool_catches_client_errors_and_blocks_disallowed_before_call() -> None:
    called: list[str] = []

    class StubClient:
        def __init__(self, behavior: Any) -> None:
            self._behavior = behavior

        async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
            called.append(name)
            if isinstance(self._behavior, Exception):
                raise self._behavior
            return self._behavior

    async def _run() -> None:
        disallowed_client = StubClient(RuntimeError("must not be called"))
        res0 = await call_bi_tool(disallowed_client, "not_allowed", {}, run_id=_RUN_ID)
        assert res0.status == "error"
        assert called == []

        res1 = await call_bi_tool(
            StubClient(ToolError("TOOL_BOOM")), "describe_dataset", {}, run_id=_RUN_ID
        )
        assert res1.status == "error"
        assert res1.warnings == ["TOOL_BOOM"]

        res2 = await call_bi_tool(
            StubClient(MCPError(-32000, "MCP_BOOM")),
            "describe_dataset",
            {},
            run_id=_RUN_ID,
        )
        assert res2.status == "error"
        assert any("MCP_BOOM" in w for w in res2.warnings)

        res3 = await call_bi_tool(
            StubClient(
                SimpleNamespace(
                    isError=False,
                    structuredContent=None,
                    content=[SimpleNamespace(text="not-json")],
                )
            ),
            "describe_dataset",
            {},
            run_id=_RUN_ID,
        )
        assert res3.status == "error"
        assert len(res3.warnings) == 1

    asyncio.run(_run())
