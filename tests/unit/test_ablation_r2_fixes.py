"""Regression tests for Milestone Re-audit R2 findings (P1-3 and P2-1)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from eval.common.telemetry import CountingLLMClient
from eval.datasets.schema import EvalCase
from eval.metrics import VariantName
from eval.runner import EvalRunnerConfig, run_evaluation
from eval.runner.replicates import (
    FatalLLMProviderError,
    _ReplicateRunState,
    _run_replicate_cases,
)
from evidence_route.contracts import LLMMessage
from evidence_route.llm import (
    OpenAICompatLLMClient,
    ReplayLLMClient,
    TokenBucketPacer,
)
from evidence_route.orchestrator.mcp_pool import MCPToolPool

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_DATASET = REPO_ROOT / "eval" / "datasets" / "dev.jsonl"


class _RealClientRunner:
    def __init__(self, client: OpenAICompatLLMClient) -> None:
        self._client = client

    async def run(self, query: str, **_: Any) -> Any:
        await self._client.complete([LLMMessage(role="user", content=query)])
        raise AssertionError("Expected quota error before returning")


@pytest.mark.anyio
@pytest.mark.parametrize("max_retries", [0, 3])
async def test_openai_429_insufficient_quota_code_aborts_replicate_on_first_call(
    max_retries: int,
) -> None:
    """HTTP 429 with error.code='insufficient_quota' and generic message aborts immediately."""
    http_calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            429,
            json={"error": {"code": "insufficient_quota", "message": "Request limit reached"}},
            request=request,
        )

    client = OpenAICompatLLMClient(
        api_key="test-key",
        base_url="http://127.0.0.1:11434/v1",
        model="gpt-4o-mini",
        read_replay=False,
        record_replay=False,
        max_retries=max_retries,
        transport=httpx.MockTransport(_handler),
    )
    lines = DEV_DATASET.read_text(encoding="utf-8").splitlines()[:3]
    cases: Sequence[EvalCase] = [EvalCase.model_validate_json(line) for line in lines]
    variants: list[VariantName] = ["M_v3"]
    state = _ReplicateRunState(
        config=EvalRunnerConfig(variants=variants, ablation="full"),
        cases=cases,
        variants=variants,
        effective_pool=cast(MCPToolPool, object()),
        effective_model=None,
        is_locked_test_run=False,
        llm_client=None,
        shared_pacer=TokenBucketPacer(),
        fallback_fn=None,
        runner_factory=lambda *_: _RealClientRunner(client),
        environ={},
        v1_checkout_dir=None,
        v1_verify_commit=True,
        active_secrets=("test-key",),
        records_by_variant={"M_v3": []},
        execution_order=[],
        rubric_version="v3",
    )
    clients = {"M_v3": CountingLLMClient(ReplayLLMClient())}
    with pytest.raises(FatalLLMProviderError, match="insufficient_quota"):
        await _run_replicate_cases(state, 1, clients, {}, {})

    assert http_calls == 1
    assert state.records_by_variant["M_v3"] == []


@pytest.mark.anyio
async def test_injected_openai_client_with_mismatched_external_http_client_timeout_rejected(
    tmp_path: Path,
) -> None:
    """Injected OpenAICompatLLMClient wrapping httpx.AsyncClient(timeout=1) must be rejected."""
    one_case = tmp_path / "one.jsonl"
    one_case.write_text(
        DEV_DATASET.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8"
    )
    transport = httpx.MockTransport(
        lambda req: httpx.Response(500, json={"error": {"message": "unreachable"}}, request=req)
    )
    async with httpx.AsyncClient(timeout=1.0, transport=transport) as ext_http:
        injected = OpenAICompatLLMClient(
            api_key="ollama",
            base_url="http://127.0.0.1:11434/v1",
            timeout_seconds=300.0,
            trust_env=False,
            max_retries=0,
            http_client=ext_http,
        )
        cfg = EvalRunnerConfig(
            dataset_path=one_case,
            mode="live",
            variants=["M_v3", "S_v3"],
            llm_timeout_seconds=300.0,
        )
        with pytest.raises(ValueError, match="timeout"):
            await run_evaluation(cfg, llm_client=injected, environ={})
