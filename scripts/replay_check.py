"""G2 replay-only equivalence harness for M_v2/S_v2/K_v2 (zero network, zero API keys).

Re-runs every ``dev_tune`` case x variant against a recorded replay directory
(``tmp/w2_live_dev_tune/replay_r2/rep_1`` or ``EVIDENCE_ROUTE_G2_REPLAY_DIR``) with
``ReplayLLMClient(replay_only=True)`` and the same case-isolated cache scoping used by
``eval.runner._CaseIsolatedReplayStore``.

The ReplayStore layer is intercepted *before* any caller can catch a replay miss: ``llm_router``,
``decomposer`` and ``single_agent`` swallow replay-miss errors and silently fall back to
deterministic execution, so counters above the store would under-report. Every ``get_llm`` lookup
is recorded as ``(scoped_key, logical_key, hit)`` in call order and compared with
``tests/golden/g2_manifest.json`` (hashes and ordered lookup keys only, no raw text).

Known boundary (T19): a replay cache hit happens before ``AnthropicLLMClient`` builds the outbound
HTTP payload (``anthropic_llm.py:239,333``), so tasks touching ``anthropic_llm`` must additionally
test outbound payload serialization against a mock transport.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from _golden_common import (
    REPO_ROOT,
    SCHEMA_VERSION,
    BoundarySpies,
    RecordingPool,
    build_record,
    build_runner,
    digest_record,
    dump_bytes,
    ensure_repo_importable,
    find_format_violations,
    write_golden_bytes,
)

MODEL = "claude-haiku-5-5"
EFFORT = "low"
MAX_TOKENS = 8000
PROMPT_VERSION = "v2"
DATA_VERSION = "v2"
DATASET = "dev_tune"
G2_VARIANTS: tuple[str, ...] = ("M_v2", "S_v2", "K_v2")
ENV_REPLAY_DIR = "EVIDENCE_ROUTE_G2_REPLAY_DIR"
DEFAULT_REPLAY_DIR = REPO_ROOT / "tmp" / "w2_live_dev_tune" / "replay_r2" / "rep_1"
MANIFEST_PATH = REPO_ROOT / "tests" / "golden" / "g2_manifest.json"
DATASET_PATH = REPO_ROOT / "eval" / "datasets" / f"{DATASET}.jsonl"

RunnerFactory = Callable[[str, Any, Any], Any]


@dataclass(frozen=True)
class Lookup:
    scoped_key: str
    logical_key: str
    hit: bool


class LookupRecordingStore:
    """Read-only case-isolated replay store that records every ``get_llm`` lookup in order."""

    def __init__(self, base_dir: Path) -> None:
        from evidence_route.orchestrator.replay import ReplayStore

        self._inner = ReplayStore(base_dir=base_dir)
        self.lookups: list[Lookup] = []
        self._case_id = ""
        self._seq = 0

    def set_active_case(self, case_id: str) -> None:
        self._case_id = case_id
        self._seq = 0
        self.lookups = []

    def get_llm(self, key: str) -> dict[str, Any] | None:
        self._seq += 1
        raw = f"{self._case_id}\0{self._seq}\0{key}".encode()
        scoped = hashlib.sha256(raw).hexdigest()
        result = self._inner.get_llm(scoped)
        self.lookups.append(Lookup(scoped, key, result is not None))
        return result


@dataclass
class CaseOutcome:
    lookup_keys: list[str]
    output_sha256: str
    misses: int


@dataclass
class Collected:
    cases: dict[str, dict[str, CaseOutcome]]
    consumed: dict[str, set[str]]

    def total(self) -> int:
        return sum(len(per_variant) for per_variant in self.cases.values())

    def misses(self) -> int:
        return sum(o.misses for per_variant in self.cases.values() for o in per_variant.values())


# --- execution ----------------------------------------------------------------------------------


def build_llm(store: Any) -> Any:
    from evidence_route.orchestrator.anthropic_llm import anthropic_cache_params
    from evidence_route.orchestrator.llm import ReplayLLMClient

    return ReplayLLMClient(
        replay_store=store,
        model=MODEL,
        prompt_version=PROMPT_VERSION,
        data_version=DATA_VERSION,
        replay_only=True,
        record_replay=False,
        cache_params=anthropic_cache_params(effort=EFFORT, max_tokens=MAX_TOKENS),
    )


async def _run_one(
    variant: str,
    case: Any,
    store: LookupRecordingStore,
    runner: Any,
    pool: RecordingPool,
    spies: BoundarySpies,
) -> CaseOutcome:
    run_id = f"eval_{variant.lower()}_{case.case_id}"
    trace_id = f"trace_{variant.lower()}_{case.case_id}"
    store.set_active_case(case.case_id)
    pool.reset()
    spies.reset()
    try:
        result = await runner.run(
            case.query,
            attached_receipt_ids=case.attached_receipt_ids,
            run_id=run_id,
            trace_id=trace_id,
        )
        record = build_record(run_id, trace_id, result, pool.calls, spies)
    except (TimeoutError, RuntimeError) as exc:
        record = {
            "run_id": run_id,
            "trace_id": trace_id,
            "error": type(exc).__name__,
            "dispatched_calls": list(pool.calls),
            "policy_decisions": list(spies.policy),
            "guard_verdicts": list(spies.guard),
        }
    return CaseOutcome(
        lookup_keys=[item.scoped_key for item in store.lookups],
        output_sha256=digest_record(record),
        misses=sum(1 for item in store.lookups if not item.hit),
    )


async def _collect_async(
    replay_dir: Path, cases: Sequence[Any], factory: RunnerFactory, pool: RecordingPool
) -> Collected:
    out: dict[str, dict[str, CaseOutcome]] = {variant: {} for variant in G2_VARIANTS}
    consumed: dict[str, set[str]] = {variant: set() for variant in G2_VARIANTS}
    with BoundarySpies() as spies:
        for variant in G2_VARIANTS:
            store = LookupRecordingStore(replay_dir / variant)
            runner = factory(variant, pool, build_llm(store))
            for case in cases:
                out[variant][case.case_id] = await _run_one(
                    variant, case, store, runner, pool, spies
                )
                consumed[variant].update(item.scoped_key for item in store.lookups if item.hit)
    return Collected(out, consumed)


def collect_replay(
    replay_dir: Path,
    *,
    cases: Sequence[Any] | None = None,
    runner_factory: RunnerFactory | None = None,
    pool: RecordingPool | None = None,
) -> Collected:
    """Run all case x variant executions replay-only; defaults are the real dev_tune wiring."""
    ensure_repo_importable()
    if cases is None:
        from eval.datasets.schema import load_eval_cases

        cases = load_eval_cases(DATASET_PATH)
    if pool is None:
        from evidence_route.orchestrator.engine import build_default_mcp_pool

        pool = RecordingPool(build_default_mcp_pool(mode="offline", record_replay=False))
    factory = runner_factory if runner_factory is not None else _default_factory
    return asyncio.run(_collect_async(replay_dir, cases, factory, pool))


def _default_factory(variant: str, pool: Any, llm: Any) -> Any:
    return build_runner(variant, pool, llm)


# --- manifest -----------------------------------------------------------------------------------


def missing_dir_problems(replay_dir: Path) -> list[str]:
    if not replay_dir.is_dir():
        return ["replay dir missing"]
    return [
        f"{variant}: llm dir missing"
        for variant in G2_VARIANTS
        if not (replay_dir / variant / "llm").is_dir()
    ]


def inventory(replay_dir: Path) -> dict[str, dict[str, str]]:
    """SHA-256 of every replay file bytes per variant (file names are opaque hashes)."""
    out: dict[str, dict[str, str]] = {}
    for variant in G2_VARIANTS:
        llm_dir = replay_dir / variant / "llm"
        files = sorted(llm_dir.glob("*.json")) if llm_dir.is_dir() else []
        out[variant] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    return out


def build_manifest(files: Mapping[str, Any], collected: Collected) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": DATASET,
        "model": MODEL,
        "variants": list(G2_VARIANTS),
        "replay_inventory": {variant: dict(files[variant]) for variant in G2_VARIANTS},
        "cases": {
            variant: {
                cid: {"lookup_keys": list(o.lookup_keys), "output_sha256": o.output_sha256}
                for cid, o in sorted(collected.cases[variant].items())
            }
            for variant in G2_VARIANTS
        },
    }


def _inventory_problems(stored: Mapping[str, Any], fresh: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    for variant in G2_VARIANTS:
        old, new = stored.get(variant, {}), fresh.get(variant, {})
        missing = sum(1 for name in old if name not in new)
        changed = sum(1 for name, digest in old.items() if name in new and new[name] != digest)
        extra = sum(1 for name in new if name not in old)
        for count, label in ((missing, "missing"), (changed, "changed"), (extra, "unexpected")):
            if count:
                problems.append(f"{variant}: inventory {label} {count}/{len(old)} file(s)")
    return problems


def _key_difference(want: Sequence[str], got: Sequence[str]) -> str:
    if len(want) != len(got):
        return f"expected {len(want)} lookups, got {len(got)}"
    index = next(i for i, (lhs, rhs) in enumerate(zip(want, got, strict=True)) if lhs != rhs)
    return f"first difference at index {index}"


def _case_problems(variant: str, stored: Mapping[str, Any], fresh: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    for cid in sorted(set(stored) | set(fresh)):
        if cid not in fresh or cid not in stored:
            state = "not executed" if cid not in fresh else "unexpected case"
            problems.append(f"{variant} {cid}: {state}")
            continue
        want, got = stored[cid], fresh[cid]
        want_keys = list(want.get("lookup_keys", []))
        if want_keys != got["lookup_keys"]:
            diff = _key_difference(want_keys, got["lookup_keys"])
            problems.append(f"{variant} {cid}: lookup_keys differ ({diff})")
        if want.get("output_sha256") != got["output_sha256"]:
            problems.append(f"{variant} {cid}: output_sha256 differs")
    return problems


def _miss_problems(collected: Collected) -> list[str]:
    return [
        f"{variant} {cid}: replay miss x{outcome.misses}"
        for variant in G2_VARIANTS
        for cid, outcome in sorted(collected.cases[variant].items())
        if outcome.misses
    ]


def _load_stored(manifest_path: Path) -> tuple[dict[str, Any], list[str]]:
    if not manifest_path.is_file():
        return {}, ["manifest file missing"]
    raw = manifest_path.read_bytes()
    problems = [f"manifest format violation {kind}" for kind in find_format_violations(raw)]
    try:
        loaded = json.loads(raw)
    except ValueError:
        return {}, [*problems, "manifest is not valid JSON"]
    return (loaded if isinstance(loaded, dict) else {}), problems


def verify_manifest(replay_dir: Path, manifest_path: Path, collected: Collected) -> list[str]:
    """Return human-safe problem lines (counts and ids only; never raw text)."""
    stored, problems = _load_stored(manifest_path)
    if not stored:
        return problems or ["manifest is empty"]
    files = inventory(replay_dir)
    expected = build_manifest(files, collected)
    problems.extend(_miss_problems(collected))
    for field in ("schema_version", "dataset", "model", "variants"):
        if stored.get(field) != expected[field]:
            problems.append(f"manifest field {field} differs")
    problems.extend(_inventory_problems(stored.get("replay_inventory", {}), files))
    for variant in G2_VARIANTS:
        stored_cases = stored.get("cases", {}).get(variant, {})
        problems.extend(_case_problems(variant, stored_cases, expected["cases"][variant]))
    if not problems and manifest_path.read_bytes() != dump_bytes(expected):
        problems.append("manifest bytes differ from canonical serialization")
    return problems


# --- CLI ----------------------------------------------------------------------------------------


def resolve_replay_dir(arg: Path | None, environ: Mapping[str, str]) -> Path:
    if arg is not None:
        return arg
    configured = environ.get(ENV_REPLAY_DIR, "").strip()
    return Path(configured) if configured else DEFAULT_REPLAY_DIR


def summary_lines(collected: Collected) -> Iterable[str]:
    for variant in G2_VARIANTS:
        per_variant = collected.cases[variant]
        lookups = sum(len(o.lookup_keys) for o in per_variant.values())
        misses = sum(o.misses for o in per_variant.values())
        yield (
            f"{variant}: cases={len(per_variant)} lookups={lookups} "
            f"consumed_files={len(collected.consumed[variant])} misses={misses}"
        )


def _write(manifest_path: Path, replay_dir: Path, collected: Collected) -> int:
    if collected.misses():
        print("\n".join(_miss_problems(collected)), file=sys.stderr)
        print(f"WRITE FAILED: {collected.misses()} replay miss(es)", file=sys.stderr)
        return 1
    manifest = build_manifest(inventory(replay_dir), collected)
    violations = find_format_violations(dump_bytes(manifest))
    if violations:
        print(f"WRITE FAILED: {', '.join(violations)}", file=sys.stderr)
        return 1
    write_golden_bytes(manifest_path, manifest)
    print(f"wrote {manifest_path.name}")
    return 0


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="G2 replay-only harness for M_v2/S_v2/K_v2.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Record the manifest (needs 0 misses).")
    mode.add_argument("--verify", action="store_true", help="Compare replay runs to the manifest.")
    parser.add_argument("--replay-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    collect: Callable[[Path], Collected] = collect_replay,
) -> int:
    args = _parse_args(argv)
    replay_dir = resolve_replay_dir(args.replay_dir, os.environ)
    problems = missing_dir_problems(replay_dir)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    collected = collect(replay_dir)
    print("\n".join(summary_lines(collected)))
    if args.write:
        return _write(args.manifest, replay_dir, collected)
    problems = verify_manifest(replay_dir, args.manifest, collected)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print(f"G2 OK: {collected.total()}/{collected.total()} case-variants, 0 misses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
