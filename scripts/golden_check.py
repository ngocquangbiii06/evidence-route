"""G1 offline equivalence golden harness: record or verify M_v2/K_v2/S_v2 outputs (0 LLM calls).

``dev`` and ``dev_tune`` keep full canonical JSON under ``tests/golden/``. ``dev_check`` keeps only
per-(variant, case_id) SHA-256 digests and never prints anything but mismatch counts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from _golden_common import (
    REPO_ROOT,
    SCHEMA_VERSION,
    VARIANTS,
    BoundarySpies,
    RecordingPool,
    digest_record,
    dump_bytes,
    ensure_repo_importable,
    find_format_violations,
    first_diff,
    run_case,
    write_golden_bytes,
)

DATASETS: tuple[str, ...] = ("dev", "dev_tune", "dev_check")
HASH_ONLY = "dev_check"
GOLDEN_DIR = REPO_ROOT / "tests" / "golden"

Records = dict[str, dict[str, Any]]
Collector = Callable[[str], Records]


def golden_path(name: str, golden_dir: Path) -> Path:
    return golden_dir / (f"{name}.sha256.json" if name == HASH_ONLY else f"{name}.json")


def build_payload(name: str, records: Records) -> dict[str, Any]:
    base: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "dataset": name}
    if name == HASH_ONLY:
        base["digests"] = {
            variant: {cid: digest_record(rec) for cid, rec in sorted(cases.items())}
            for variant, cases in records.items()
        }
    else:
        base["records"] = records
    return base


def write_dataset(name: str, records: Records, golden_dir: Path) -> Path:
    payload = build_payload(name, records)
    violations = find_format_violations(dump_bytes(payload))
    if violations:
        raise ValueError(f"{name}: refusing to write golden ({', '.join(violations)})")
    path = golden_path(name, golden_dir)
    write_golden_bytes(path, payload)
    return path


def _hash_only_problems(stored: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for variant in sorted(set(stored["digests"]) | set(expected["digests"])):
        golden = stored["digests"].get(variant, {})
        fresh = expected["digests"].get(variant, {})
        total = len(golden)
        missing = sum(1 for cid in golden if cid not in fresh)
        mismatched = sum(1 for cid, dig in golden.items() if cid in fresh and fresh[cid] != dig)
        extra = sum(1 for cid in fresh if cid not in golden)
        for count, label in ((mismatched, "mismatched"), (missing, "missing")):
            if count:
                problems.append(f"{HASH_ONLY} {variant}: {count}/{total} {label}")
        if extra:
            problems.append(f"{HASH_ONLY} {variant}: {extra} unexpected case(s)")
    return problems


def _full_problems(name: str, stored: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    old, new = stored.get("records", {}), expected["records"]
    for variant in sorted(set(old) | set(new)):
        old_cases, new_cases = old.get(variant, {}), new.get(variant, {})
        for cid in sorted(set(old_cases) | set(new_cases)):
            if cid not in old_cases or cid not in new_cases:
                state = "unexpected" if cid not in old_cases else "missing"
                problems.append(f"{name} {variant} {cid}: {state}")
                continue
            where = first_diff(old_cases[cid], new_cases[cid])
            if where is not None:
                problems.append(f"{name} {variant} {cid}: differs at {where}")
    return problems


def verify_dataset(name: str, records: Records, golden_dir: Path) -> list[str]:
    """Compare fresh records with the stored golden; return human-safe problem lines."""
    path = golden_path(name, golden_dir)
    if not path.is_file():
        return [f"{name}: golden file missing"]
    raw = path.read_bytes()
    problems = [f"{name}: format violation {kind}" for kind in find_format_violations(raw)]
    expected = build_payload(name, records)
    try:
        stored = json.loads(raw)
    except ValueError:
        return [*problems, f"{name}: golden file is not valid JSON"]
    if name == HASH_ONLY:
        found = _hash_only_problems(stored, expected)
    else:
        found = _full_problems(name, stored, expected)
    problems.extend(found)
    if not problems and raw != dump_bytes(expected):
        problems.append(f"{name}: bytes differ from canonical serialization")
    return problems


async def _collect_async(name: str) -> Records:
    from eval.datasets.schema import load_eval_cases
    from evidence_route.orchestrator.engine import build_default_mcp_pool

    cases = load_eval_cases(REPO_ROOT / "eval" / "datasets" / f"{name}.jsonl")
    pool = RecordingPool(build_default_mcp_pool(mode="offline", record_replay=False))
    out: Records = {variant: {} for variant in VARIANTS}
    with BoundarySpies() as spies:
        for case in cases:
            for variant in VARIANTS:
                out[variant][case.case_id] = await run_case(variant, case, pool, spies)
    return out


def collect_dataset(name: str) -> Records:
    ensure_repo_importable()
    return asyncio.run(_collect_async(name))


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="G1 offline golden harness for M_v2/K_v2/S_v2.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Record goldens from current code.")
    mode.add_argument("--verify", action="store_true", help="Compare current output to goldens.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--golden-dir", type=Path, default=GOLDEN_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, collect: Collector = collect_dataset) -> int:
    args = _parse_args(argv)
    fresh = {name: collect(name) for name in args.datasets}
    if args.write:
        try:
            for name, records in fresh.items():
                print(f"wrote {write_dataset(name, records, args.golden_dir).name}")
        except ValueError as exc:
            print(f"WRITE FAILED: {exc}", file=sys.stderr)
            return 1
        return 0
    failed = False
    for name, records in fresh.items():
        problems = verify_dataset(name, records, args.golden_dir)
        failed = failed or bool(problems)
        print("\n".join(problems) if problems else f"golden OK: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
