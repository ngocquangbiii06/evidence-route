"""Case execution, v1 single-replicate loop, and isolated multi-replicate runner."""

from __future__ import annotations

import importlib
import json
import re
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from eval.common.telemetry import (
    CaseIsolatedReplayStore,
    CountingLLMClient,
    extract_client_secrets,
    merge_secrets,
    scrub_evidence_items,
    scrub_final_response,
    scrub_trace_steps,
)
from eval.datasets.schema import EvalCase
from eval.grade import RubricVersion, grade_case
from eval.metrics import CaseExecutionRecord, VariantName
from eval.runner.ablation_hooks import StrictAblationReplayMissError, StrictAblationReplayStore
from eval.runner.config import _REPO_ROOT, EvalRunnerConfig, VariantRunnerFactory
from eval.runner.isolation import (
    _build_error_run_result,
    _build_in_process_variant_runner,
    _clone_isolated_injected_client,
    _innermost_llm_client,
    _require_locked_live_replay_policy,
    _validate_injected_llm_client_for_locked_test,
    _validate_live_constraints,
    build_locked_llm_client,
)
from eval.v1_bridge import DEFAULT_V1_WORKTREE_DIR, V1FreezeBridgeRunner
from evidence_route.contracts import LLMClient
from evidence_route.llm import (
    FallbackFn,
    LLMClientError,
    OpenAICompatLLMClient,
    TokenBucketPacer,
    scrub_secrets,
)
from evidence_route.llm.replay import ReplayStore
from evidence_route.orchestrator.engine import EngineRunResult
from evidence_route.orchestrator.mcp_pool import MCPToolPool


@dataclass
class _ReplicateRunState:
    config: EvalRunnerConfig
    cases: Sequence[EvalCase]
    variants: Sequence[VariantName]
    effective_pool: MCPToolPool
    effective_model: str | None
    is_locked_test_run: bool
    llm_client: LLMClient | None
    shared_pacer: TokenBucketPacer
    fallback_fn: FallbackFn | None
    runner_factory: VariantRunnerFactory | None
    environ: Mapping[str, str] | None
    v1_checkout_dir: Path | None
    v1_verify_commit: bool
    active_secrets: tuple[str, ...]
    records_by_variant: dict[VariantName, list[CaseExecutionRecord]]
    execution_order: list[tuple[str, VariantName]]
    llm_client_label: str = ""
    rubric_version: RubricVersion = "v2"
    use_v2_bridge: bool = False
    v2_checkout_dir: Path | None = None
    v2_verify_tag: bool = True


def _resolve_dataset_split(cases: Sequence[EvalCase]) -> str:
    splits = sorted({case.split for case in cases})
    return splits[0] if len(splits) == 1 else "+".join(splits)


def _write_utf8_output(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def _record_case_result(
    state: _ReplicateRunState,
    variant: VariantName,
    case: EvalCase,
    result: EngineRunResult,
    *,
    run_index: int,
    cache_hits: int,
    cost_usd: float,
) -> None:
    grade = grade_case(
        case, result.response, result.trace, result.evidence, rubric_version=state.rubric_version
    )
    state.records_by_variant[variant].append(
        CaseExecutionRecord(
            case=case,
            grade=grade,
            trace=scrub_trace_steps(result.trace, secrets=state.active_secrets),
            response=scrub_final_response(result.response, secrets=state.active_secrets),
            evidence=scrub_evidence_items(result.evidence, secrets=state.active_secrets),
            run_index=run_index,
            cache_hits=cache_hits,
            estimated_cost_usd=cost_usd,
        )
    )


_FATAL_LLM_ERROR_RE = re.compile(
    r"\b(?:http|status(?:[_ ]code)?|error)\s*[:=]?\s*40[123]\b"
    r"|insufficient[_ ]quota|\bquota\b|\bcredits?\b|\bbilling\b|payment required"
    r"|invalid[_ ]api[_ ]key|incorrect api key|invalid x-api-key"
    r"|authentication[_ ]error|permission[_ ]error|\bunauthorized\b|access denied|\bforbidden\b",
    re.IGNORECASE,
)


class FatalLLMProviderError(RuntimeError):
    """Non-recoverable quota/credit/billing/auth failure that aborts the whole evaluation run."""


def _is_fatal_llm_error(exc: BaseException) -> bool:
    if not isinstance(exc, (LLMClientError, RuntimeError)):
        return False
    for cur in (exc, exc.__cause__, exc.__context__):
        if cur is None:
            continue
        code = getattr(cur, "status_code", None)
        if code is None and (resp := getattr(cur, "response", None)) is not None:
            code = getattr(resp, "status_code", None)
        if isinstance(code, int) and code in {401, 402, 403}:
            return True
    return bool(_FATAL_LLM_ERROR_RE.search(str(exc)))


def _raise_if_fatal_llm_error(exc: BaseException, secrets: Sequence[str]) -> None:
    if _is_fatal_llm_error(exc):
        detail = scrub_secrets(str(exc), secrets=secrets)
        raise FatalLLMProviderError(f"Aborting run on non-recoverable LLM error: {detail}") from exc


async def _execute_in_process_case(
    state: _ReplicateRunState,
    variant: VariantName,
    case: EvalCase,
    counting_client: CountingLLMClient,
    *,
    run_id: str,
    trace_id: str,
) -> tuple[EngineRunResult, int, float]:
    runner = (
        state.runner_factory(variant, state.effective_pool, counting_client)
        if state.runner_factory is not None
        else _build_in_process_variant_runner(
            variant, state.effective_pool, counting_client, ablation=state.config.ablation
        )
    )
    with counting_client.capture() as telemetry:
        try:
            result = await runner.run(
                case.query,
                attached_receipt_ids=case.attached_receipt_ids,
                run_id=run_id,
                trace_id=trace_id,
            )
        except StrictAblationReplayMissError:
            raise
        except (TimeoutError, LLMClientError, RuntimeError) as exc:
            _raise_if_fatal_llm_error(exc, state.active_secrets)
            result = _build_error_run_result(
                run_id=run_id, trace_id=trace_id, exc=exc, secrets=state.active_secrets
            )
    return result, telemetry.cache_hits, telemetry.cost_usd


async def _execute_v1_bridge_case(
    rep_v1_bridge: Any,
    case: EvalCase,
    *,
    run_id: str,
    trace_id: str,
    active_secrets: Sequence[str],
) -> tuple[EngineRunResult, int, float]:
    try:
        result = await rep_v1_bridge.run(
            case.query,
            attached_receipt_ids=case.attached_receipt_ids,
            run_id=run_id,
            trace_id=trace_id,
        )
        return result, rep_v1_bridge.last_cache_hits, rep_v1_bridge.last_cost_usd
    except (TimeoutError, LLMClientError, RuntimeError) as exc:
        _raise_if_fatal_llm_error(exc, active_secrets)
        result = _build_error_run_result(
            run_id=run_id, trace_id=trace_id, exc=exc, secrets=active_secrets
        )
        return result, 0, 0.0


def _validate_replicate_client_and_replay(
    state: _ReplicateRunState, replay_store: ReplayStore | None
) -> Path | None:
    configured_root = replay_store.base_dir if replay_store is not None else state.config.replay_dir
    if state.is_locked_test_run and state.config.mode == "live":
        _require_locked_live_replay_policy(
            record_replay=state.config.record_replay, replay_dir=configured_root
        )
    if state.llm_client is not None and state.is_locked_test_run:
        _validate_injected_llm_client_for_locked_test(state.llm_client, mode=state.config.mode)
    _validate_live_constraints(
        state.config, llm_client=state.llm_client,
        effective_model=state.effective_model, environ=state.environ,
    )  # fmt: skip
    return configured_root


async def _run_single_replicate_v1(
    state: _ReplicateRunState,
    *,
    replay_store: ReplayStore | None,
    pacer: TokenBucketPacer | None,
) -> str:
    """Preserve exact v1 single-replicate shared-client behavior."""
    cfg = state.config
    _validate_replicate_client_and_replay(state, replay_store)
    if state.llm_client is not None:
        base_client = state.llm_client
    else:
        store = replay_store if replay_store is not None else ReplayStore(base_dir=cfg.replay_dir)
        base_client = build_locked_llm_client(
            mode=cfg.mode,
            is_locked_test_run=state.is_locked_test_run,
            replay_store=store,
            pacer=pacer,
            model=state.effective_model,
            prompt_version=cfg.prompt_version,
            data_version=cfg.data_version,
            record_replay=cfg.record_replay,
            fallback_fn=state.fallback_fn,
            environ=state.environ,
            timeout_seconds=cfg.llm_timeout_seconds,
            local_only=cfg.local_only,
        )

    counting_client = CountingLLMClient(base_client)
    state.active_secrets = merge_secrets(
        state.active_secrets, extract_client_secrets(base_client, environ=state.environ)
    )
    label = scrub_secrets(repr(base_client), secrets=state.active_secrets)

    async with AsyncExitStack() as exit_stack:
        if state.llm_client is None and isinstance(base_client, OpenAICompatLLMClient):
            await exit_stack.enter_async_context(base_client)
        shared_clients = {variant: counting_client for variant in state.variants}
        await _run_replicate_cases(state, 1, shared_clients, {}, {})
    return label


def _write_replicate_checkpoint(
    partial_json_path: Path,
    state: _ReplicateRunState,
    *,
    rep_num: int,
    manifest_sha256: str | None,
) -> None:
    payload = {
        "completed_replicates": rep_num,
        "total_replicates": state.config.n_runs,
        "dataset_name": state.config.dataset_path.name,
        "manifest_sha256": manifest_sha256,
        "execution_records": {
            str(v): [r.model_dump(mode="json") for r in recs]
            for v, recs in state.records_by_variant.items()
        },
    }
    _write_utf8_output(
        partial_json_path,
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )


def _build_v1_bridge(state: _ReplicateRunState, variant_replay_dir: Path) -> V1FreezeBridgeRunner:
    cfg = state.config
    return V1FreezeBridgeRunner(
        v1_checkout_dir=state.v1_checkout_dir, repo_root=_REPO_ROOT,
        worktree_dir=cfg.v1_worktree_dir or DEFAULT_V1_WORKTREE_DIR,
        receipts_dir=cfg.receipts_dir,
        legal_chunks_path=_REPO_ROOT / "data" / "replay" / "legal_chunks.json",
        bi_demo_dir=_REPO_ROOT / "configs" / "bi_demo", mode=cfg.mode,
        is_locked_test_run=state.is_locked_test_run, replay_dir=variant_replay_dir,
        record_replay=cfg.record_replay, model=state.effective_model,
        prompt_version="v1", data_version=cfg.data_version,
        verify_commit=state.v1_verify_commit, environ=state.environ,
    )  # fmt: skip


def _build_v2_bridge(state: _ReplicateRunState, variant_replay_dir: Path) -> Any:
    bridge_mod = importlib.import_module("eval.version_bridge")
    return bridge_mod.build_runner_bridge(
        config=state.config,
        repo_root=_REPO_ROOT,
        effective_model=state.effective_model,
        is_locked_test_run=state.is_locked_test_run,
        replay_dir=variant_replay_dir,
        checkout_dir=state.v2_checkout_dir,
        verify_tag=state.v2_verify_tag,
        environ=state.environ,
    )


async def _prepare_replicate_clients(
    state: _ReplicateRunState, isolated_root: Path, rep_num: int, rep_stack: AsyncExitStack
) -> tuple[
    dict[VariantName, CountingLLMClient],
    dict[VariantName, CaseIsolatedReplayStore],
    dict[VariantName, Any],
]:
    cfg = state.config
    clients: dict[VariantName, CountingLLMClient] = {}
    stores: dict[VariantName, CaseIsolatedReplayStore] = {}
    bridges: dict[VariantName, Any] = {}
    for v in state.variants:
        v_dir = isolated_root / f"rep_{rep_num}" / v
        if state.runner_factory is None and (v == "M_v1" or (v == "M_v2" and state.use_v2_bridge)):
            if cfg.local_only or cfg.llm_timeout_seconds is not None:
                raise ValueError(
                    f"Bridge variant {v!r} does not support --local-only or --llm-timeout-seconds."
                )
            b = _build_v1_bridge(state, v_dir) if v == "M_v1" else _build_v2_bridge(state, v_dir)
            bridges[v] = await rep_stack.enter_async_context(b)
            continue
        raw_store = CaseIsolatedReplayStore(base_dir=v_dir)
        strict = v == "M_v3" and cfg.ablation is not None and cfg.mode == "offline"
        v_store = cast(ReplayStore, StrictAblationReplayStore(raw_store)) if strict else raw_store
        if state.llm_client is not None:
            v_base, uses_store = await _clone_isolated_injected_client(
                state.llm_client, variant_store=v_store, mode=cfg.mode,
                record_replay=cfg.record_replay, shared_pacer=state.shared_pacer,
                rep_stack=rep_stack,
            )  # fmt: skip
            if strict and (
                not uses_store
                or getattr(_innermost_llm_client(v_base), "read_replay", True) is False
            ):
                raise ValueError(
                    "Injected llm_client must support replay_store for offline strict ablation."
                )
            if uses_store:
                stores[v] = raw_store
            clients[v] = CountingLLMClient(v_base)
            continue
        v_base = build_locked_llm_client(
            mode=cfg.mode,
            is_locked_test_run=state.is_locked_test_run,
            replay_store=v_store,
            pacer=state.shared_pacer,
            model=state.effective_model,
            prompt_version=cfg.prompt_version,
            data_version=cfg.data_version,
            read_replay=(cfg.mode != "live"),
            record_replay=cfg.record_replay,
            fallback_fn=state.fallback_fn,
            environ=state.environ,
            timeout_seconds=cfg.llm_timeout_seconds,
            local_only=cfg.local_only,
        )
        if isinstance(v_base, OpenAICompatLLMClient):
            await rep_stack.enter_async_context(v_base)
        state.active_secrets = merge_secrets(
            state.active_secrets, extract_client_secrets(v_base, environ=state.environ)
        )
        if not state.llm_client_label:
            state.llm_client_label = scrub_secrets(repr(v_base), secrets=state.active_secrets)
        stores[v] = raw_store
        clients[v] = CountingLLMClient(v_base)
    return clients, stores, bridges


async def _run_replicate_cases(
    state: _ReplicateRunState,
    rep_num: int,
    rep_clients: Mapping[VariantName, CountingLLMClient],
    rep_stores: Mapping[VariantName, CaseIsolatedReplayStore],
    rep_bridges: Mapping[VariantName, Any],
) -> None:
    run_index, suffix = rep_num - 1, (f"_rep{rep_num}" if state.config.n_runs > 1 else "")
    for idx, case in enumerate(state.cases):
        off = (rep_num - 1 + idx) % len(state.variants)
        for v in [*state.variants[off:], *state.variants[:off]]:
            state.execution_order.append((case.case_id, v))
            rid, tid = (
                f"eval_{v.lower()}_{case.case_id}{suffix}",
                f"trace_{v.lower()}_{case.case_id}{suffix}",
            )
            if v in rep_stores:
                rep_stores[v].set_active_case(case.case_id)
            if v in rep_bridges:
                res, hits, cost = await _execute_v1_bridge_case(
                    rep_bridges[v],
                    case,
                    run_id=rid,
                    trace_id=tid,
                    active_secrets=state.active_secrets,
                )
            else:
                res, hits, cost = await _execute_in_process_case(
                    state, v, case, rep_clients[v], run_id=rid, trace_id=tid
                )
            _record_case_result(
                state, v, case, res, run_index=run_index, cache_hits=hits, cost_usd=cost
            )


async def _run_isolated_replicates(
    state: _ReplicateRunState,
    *,
    replay_store: ReplayStore | None,
    verified_sha256: str | None,
    partial_json_path: Path | None,
) -> str:
    root = _validate_replicate_client_and_replay(state, replay_store)
    if state.llm_client is not None:
        state.llm_client_label = scrub_secrets(repr(state.llm_client), secrets=state.active_secrets)
    async with AsyncExitStack() as outer:
        iso_root = (
            Path(root)
            if root is not None
            else Path(
                outer.enter_context(tempfile.TemporaryDirectory(prefix="evidence_route_eval_rep_"))
            )
        )
        for rep_num in range(1, state.config.n_runs + 1):
            async with AsyncExitStack() as rep_stack:
                clients, stores, bridges = await _prepare_replicate_clients(
                    state, iso_root, rep_num, rep_stack
                )
                await _run_replicate_cases(state, rep_num, clients, stores, bridges)
            if partial_json_path is not None:
                _write_replicate_checkpoint(
                    partial_json_path, state, rep_num=rep_num, manifest_sha256=verified_sha256
                )
    return state.llm_client_label
