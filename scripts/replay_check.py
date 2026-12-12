"""G2-v3 replay-only equivalence harness for M_v3/S_v3/K_v3 (zero network, zero API keys).

Checks dev_tune lookups, inventory and hashes, recording misses before fallbacks swallow them.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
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
PROMPT_VERSION = "v3"
DATA_VERSION = "v2"
DATASET = "dev_tune"
G2_VARIANTS: tuple[str, ...] = ("M_v3", "S_v3", "K_v3")
ALLOW_ENTRY_KEYS = frozenset({"rule", "reason", "case_ids"})
ALLOW_FORBIDDEN_CHARS = frozenset("*?[]{}()|^$\\+")
ENV_REPLAY_DIR = "EVIDENCE_ROUTE_G2_REPLAY_DIR"
DEFAULT_REPLAY_DIR = REPO_ROOT / "tmp" / "w1_live_g2_v3" / "rep_1"
MANIFEST_PATH = REPO_ROOT / "tests" / "golden" / "g2_v3_manifest.json"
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
        from evidence_route.llm.replay import ReplayStore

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


def build_llm(store: Any) -> Any:
    from evidence_route.llm import ReplayLLMClient
    from evidence_route.llm.anthropic import anthropic_cache_params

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
    factory = runner_factory if runner_factory is not None else build_runner
    return asyncio.run(_collect_async(replay_dir, cases, factory, pool))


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


def _case_problems(
    variant: str,
    stored: Mapping[str, Any],
    fresh: Mapping[str, Any],
    allowed: Collection[str] = (),
) -> list[str]:
    """Per-case diffs; only `output_sha256` of `allowed` ids is waived (and must really change)."""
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
        if want.get("output_sha256") != got["output_sha256"] and cid not in allowed:
            problems.append(f"{variant} {cid}: output_sha256 differs")
    for cid in sorted(allowed):
        if not (cid in stored and cid in fresh and _digest(stored[cid]) != _digest(fresh[cid])):
            problems.append(
                f"{variant} {cid}: declared in allow-output-diff but output_sha256 unchanged"
            )
    return problems


def _digest(case: Mapping[str, Any]) -> Any:
    return case.get("output_sha256")


def _allow_entry_problems(variant: str, entry: Any, seen: set[str]) -> list[str]:
    where = f"allow-output-diff {variant}"
    if not isinstance(entry, dict) or set(entry) != ALLOW_ENTRY_KEYS:
        return [f"{where}: entry needs exactly rule, reason, case_ids"]
    problems = [
        f"{where}: {key} must be a non-empty string"
        for key in ("rule", "reason")
        if not isinstance(entry[key], str) or not entry[key].strip()
    ]
    ids = entry["case_ids"]
    if not isinstance(ids, list) or not ids:
        return [*problems, f"{where}: case_ids must be a non-empty list"]
    for cid in ids:
        if not isinstance(cid, str) or not cid.strip() or ALLOW_FORBIDDEN_CHARS & set(cid):
            problems.append(f"{where}: case_ids must be literal ids (no wildcard or regex)")
        elif cid in seen:
            problems.append(f"{where}: duplicate case id {cid}")
        else:
            seen.add(cid)
    return problems


def load_allow_output_diff(path: Path) -> tuple[dict[str, set[str]], list[str]]:
    """Strict `{"variants": {"M_v3": [{rule, reason, case_ids}]}}` -> declared ids per variant."""
    try:
        raw = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}, ["allow-output-diff: file missing or not valid JSON"]
    variants = raw.get("variants") if isinstance(raw, dict) and set(raw) == {"variants"} else None
    if not isinstance(variants, dict) or not set(variants) <= set(G2_VARIANTS):
        return {}, ["allow-output-diff: expected {'variants': {<M_v3|S_v3|K_v3>: [entries]}}"]
    allowed: dict[str, set[str]] = {}
    problems: list[str] = []
    for variant, entries in variants.items():
        seen: set[str] = set()
        if isinstance(entries, list):
            for entry in entries:
                problems.extend(_allow_entry_problems(variant, entry, seen))
        else:
            problems.append(f"allow-output-diff {variant}: expected a list of entries")
        allowed[variant] = seen
    return allowed, problems


def _miss_problems(collected: Collected) -> list[str]:
    if not collected.misses():
        return []
    return [
        f"{variant} {cid}: replay miss x{outcome.misses}"
        for variant in G2_VARIANTS
        for cid, outcome in sorted(collected.cases[variant].items())
        if outcome.misses
    ]


def _unconsumed_problems(files: Mapping[str, Any], collected: Collected) -> list[str]:
    return [
        f"{v}: unconsumed replay {n}/{len(files.get(v, {}))} file(s)"
        for v in G2_VARIANTS
        if (n := len(set(files.get(v, {})) - {f"{k}.json" for k in collected.consumed[v]}))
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


def verify_manifest(
    replay_dir: Path,
    manifest_path: Path,
    collected: Collected,
    allowed: Mapping[str, Collection[str]] | None = None,
) -> list[str]:
    """Return human-safe problem lines (counts and ids only; never raw text).

    `allowed` waives only the `output_sha256 differs` line of declared (variant, case) pairs; replay
    misses, lookup_keys, inventory and manifest fields are never waived."""
    stored, problems = _load_stored(manifest_path)
    if not stored:
        return problems or ["manifest is empty"]
    files = inventory(replay_dir)
    expected = build_manifest(files, collected)
    problems.extend(_miss_problems(collected))
    problems.extend(_unconsumed_problems(files, collected))
    for field in ("schema_version", "dataset", "model", "variants"):
        if stored.get(field) != expected[field]:
            problems.append(f"manifest field {field} differs")
    problems.extend(_inventory_problems(stored.get("replay_inventory", {}), files))
    for variant in G2_VARIANTS:
        stored_cases = stored.get("cases", {}).get(variant, {})
        fresh_cases, waived = expected["cases"][variant], (allowed or {}).get(variant, ())
        problems.extend(_case_problems(variant, stored_cases, fresh_cases, waived))
        for cid in waived:  # the byte check keeps the locked W1-C digest for declared cases
            if cid in fresh_cases and cid in stored_cases:
                fresh_cases[cid]["output_sha256"] = _digest(stored_cases[cid])
    if not problems and manifest_path.read_bytes() != dump_bytes(expected):
        problems.append("manifest bytes differ from canonical serialization")
    return problems


def _output_problems(path: Path, collected: Collected) -> list[str]:
    try:
        expected = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return ["expected-outputs: file missing or not valid JSON"]
    actual = {
        variant: {cid: row.output_sha256 for cid, row in sorted(rows.items())}
        for variant, rows in sorted(collected.cases.items())
    }
    if not isinstance(expected, dict) or expected.keys() != actual.keys():
        return ["expected-outputs: variants differ"]
    problems = []
    for v, rows in actual.items():
        want = expected[v]
        if not isinstance(want, dict) or want.keys() != rows.keys():
            problems.append(f"expected-outputs {v}: case population differs (actual={len(rows)})")
        elif drift := sum(want[cid] != digest for cid, digest in rows.items()):
            problems.append(f"expected-outputs {v}: {drift} drifted digests")
    return problems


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
    files = inventory(replay_dir)
    if unconsumed := _unconsumed_problems(files, collected):
        print("\n".join(unconsumed), file=sys.stderr)
        print("WRITE FAILED: unconsumed replay file(s)", file=sys.stderr)
        return 1
    manifest = build_manifest(files, collected)
    violations = find_format_violations(dump_bytes(manifest))
    if violations:
        print(f"WRITE FAILED: {', '.join(violations)}", file=sys.stderr)
        return 1
    write_golden_bytes(manifest_path, manifest)
    print(f"wrote {manifest_path.name}")
    return 0


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="G2-v3 replay-only harness for M_v3/S_v3/K_v3.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Record the manifest (needs 0 misses).")
    mode.add_argument("--verify", action="store_true", help="Compare replay runs to the manifest.")
    parser.add_argument("--replay-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--allow-output-diff",
        type=Path,
        default=None,
        help="--verify only: JSON of (variant, case_id) pairs whose output_sha256 may change.",
    )
    parser.add_argument(
        "--expected-outputs",
        type=Path,
        default=None,
        help="Optional JSON file mapping variant -> case_id -> expected unwaived output_sha256",
    )
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None, *, collect: Callable[[Path], Collected] = collect_replay
) -> int:
    args = _parse_args(argv)
    allowed: dict[str, set[str]] | None = None
    if args.allow_output_diff is not None:
        allowed, bad = load_allow_output_diff(args.allow_output_diff)
        bad = bad or (["--allow-output-diff needs --verify"] if args.write else [])
        if bad:
            print("\n".join(bad), file=sys.stderr)
            return 1
    replay_dir = resolve_replay_dir(args.replay_dir, os.environ)
    problems = missing_dir_problems(replay_dir)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    collected = collect(replay_dir)
    print("\n".join(summary_lines(collected)))
    if args.write:
        return _write(args.manifest, replay_dir, collected)
    problems = verify_manifest(replay_dir, args.manifest, collected, allowed)
    if args.expected_outputs is not None:
        problems.extend(_output_problems(args.expected_outputs, collected))
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print(f"G2 OK: {collected.total()}/{collected.total()} case-variants, 0 misses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
