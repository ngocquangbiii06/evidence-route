"""Standalone NDJSON worker subprocess for v1-freeze M_v1 (zero v2 imports)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _collect_worker_env_secrets(environ: Mapping[str, str]) -> tuple[str, ...]:
    found: list[str] = []
    for key in ("LLM_API_KEY", "ANTHROPIC_API_KEY"):
        val = environ.get(key, "").strip()
        if val and val not in found:
            found.append(val)
    return tuple(found)


@dataclass
class _WorkerTelemetry:
    calls: int = 0
    cache_hits: int = 0
    cost_usd: float = 0.0


class _WorkerCountingLLMClient:
    """Minimal telemetry wrapper used inside the isolated v1 worker subprocess."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self._active: _WorkerTelemetry | None = None

    @contextmanager
    def capture(self) -> Iterator[_WorkerTelemetry]:
        telemetry = _WorkerTelemetry()
        self._active = telemetry
        try:
            yield telemetry
        finally:
            self._active = None

    async def complete(
        self,
        messages: Sequence[Any],
        tools: Sequence[dict[str, Any]] | None = None,
        schema: Any = None,
    ) -> Any:
        response = await self.inner.complete(messages, tools=tools, schema=schema)
        is_cached = bool(getattr(response, "cache_hit", getattr(response, "cached", False)))
        raw_cost = getattr(getattr(response, "usage", None), "cost_usd", None)
        call_cost = float(raw_cost) if raw_cost is not None else 0.0
        if not math.isfinite(call_cost) or call_cost < 0.0:
            call_cost = 0.0

        if self._active is not None:
            self._active.calls += 1
            if is_cached:
                self._active.cache_hits += 1
            self._active.cost_usd = math.fsum((self._active.cost_usd, call_cost))
        return response


def _sanitize_worker_sys_path(v1_checkout_dir: Path) -> None:
    v1_root = v1_checkout_dir.resolve()
    v1_src = (v1_root / "src").resolve()
    v2_root = _REPO_ROOT.resolve()
    v2_src = (v2_root / "src").resolve()

    cleaned: list[str] = [str(v1_src), str(v1_root)]
    for entry in sys.path:
        if not entry:
            continue
        try:
            resolved = Path(entry).resolve()
        except OSError:
            cleaned.append(entry)
            continue
        if resolved in {v1_src, v1_root}:
            continue
        if v1_root != v2_root and resolved in {v2_src, v2_root}:
            continue
        cleaned.append(entry)
    sys.path[:] = cleaned


def _import_v1_runtime(v1_checkout_dir: Path) -> dict[str, Any]:
    import evidence_route

    pkg_file = getattr(evidence_route, "__file__", None)
    if pkg_file is None or not Path(pkg_file).resolve().is_relative_to(v1_checkout_dir):
        raise RuntimeError(
            f"v1 worker imported evidence_route from unexpected location {pkg_file!r} "
            f"(expected under {v1_checkout_dir})."
        )

    import evidence_route.mcp_servers.legal as v1_legal
    import evidence_route.mcp_servers.receipt as v1_receipt
    import evidence_route.orchestrator.bi_normalize as v1_bi
    import evidence_route.orchestrator.engine as v1_engine
    import evidence_route.orchestrator.llm as v1_llm
    import evidence_route.orchestrator.mcp_pool as v1_mcp_pool
    import evidence_route.orchestrator.replay as v1_replay

    return {
        "legal": v1_legal,
        "receipt": v1_receipt,
        "bi": v1_bi,
        "engine": v1_engine,
        "llm": v1_llm,
        "mcp_pool": v1_mcp_pool,
        "replay": v1_replay,
    }


def _load_legal_backend(legal_chunks_path: Path, v1_legal: Any) -> Any:
    from pydantic import ValidationError

    try:
        return v1_legal.InMemoryLegalBackend.from_json_file(legal_chunks_path)
    except ValidationError:
        raw_legal = json.loads(legal_chunks_path.read_text(encoding="utf-8"))
        raw_items = raw_legal if isinstance(raw_legal, list) else raw_legal.get("passages", [])
        allowed_fields = set(v1_legal.LegalPassage.model_fields.keys())
        passages = [
            v1_legal.LegalPassage.model_validate(
                {k: v for k, v in item.items() if k in allowed_fields}
            )
            for item in raw_items
        ]
        return v1_legal.InMemoryLegalBackend(passages)


def _build_worker_mcp_pool(
    args: argparse.Namespace,
    v1_checkout_dir: Path,
    runtime: Mapping[str, Any],
) -> Any:
    legal_backend = _load_legal_backend(Path(args.legal_chunks_path).resolve(), runtime["legal"])
    bi_demo_dir = Path(args.bi_demo_dir).resolve()
    receipts_dir = Path(args.receipts_dir).resolve()
    config_path = v1_checkout_dir / "configs" / "agents.yaml"

    v1_bi = runtime["bi"]
    servers = {
        "legal": runtime["legal"].build_legal_server(legal_backend),
        "bi": v1_bi.build_bi_demo_server(
            csv_path=bi_demo_dir / "sales_vnd.csv",
            contract_path=bi_demo_dir / "business_config.json",
            policy_path=bi_demo_dir / "data_policy.json",
        ),
        "receipt": runtime["receipt"].build_receipt_server(fixtures_dir=receipts_dir),
    }
    normalizers = {
        "bi": lambda tool, raw, _args, run_id: v1_bi.normalize_bi_result(tool, raw, run_id=run_id)
    }
    return runtime["mcp_pool"].MCPToolPool(
        config_path=config_path,
        servers=servers,
        normalizers=normalizers,
        replay_store=None,
        replay_only=False,
        record_replay=False,
    )
