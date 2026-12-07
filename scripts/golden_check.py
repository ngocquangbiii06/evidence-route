"""G1 offline equivalence golden harness: record or verify M_v2/K_v2/S_v2 outputs (0 LLM calls).

``dev`` and ``dev_tune`` keep full canonical JSON under ``tests/golden/``. The sealed ``dev_check``
and ``dev_v3_check`` keep only per-(variant, case_id) SHA-256 digests and never print anything
but mismatch counts.

``--allow-diff <manifest>`` accepts pre-declared golden changes: open datasets list literal
``case_ids`` per business rule (undeclared or declared-but-unchanged cases fail); hash-only
``*_check`` datasets accept only a ``max_changed`` count and never print case identifiers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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

DATASETS: tuple[str, ...] = ("dev", "dev_tune", "dev_check", "dev_v3_check")
GOLDEN_DIR = REPO_ROOT / "tests" / "golden"

Records = dict[str, dict[str, Any]]
Collector = Callable[[str], Records]
Diff = tuple[str, str]

_WILDCARD_CHARS = frozenset("*?[]{}()|^$\\+")
_OPEN_GROUP_KEYS = frozenset({"rule", "reason", "case_ids"})
_HIDDEN_KEYS = frozenset({"rule", "reason", "max_changed"})


class ManifestError(ValueError):
    """An ``--allow-diff`` manifest violates its schema."""


@dataclass(frozen=True)
class Allowance:
    """Declared golden drift for one dataset: literal case ids (open) or a count (hash-only)."""

    case_ids: frozenset[str] = frozenset()
    max_changed: int = 0


def is_hash_only(name: str) -> bool:
    return name.endswith("_check")


def golden_path(name: str, golden_dir: Path) -> Path:
    return golden_dir / (f"{name}.sha256.json" if is_hash_only(name) else f"{name}.json")


def build_payload(name: str, records: Records) -> dict[str, Any]:
    base: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "dataset": name}
    if is_hash_only(name):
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


def _hash_only_problems(name: str, stored: dict[str, Any], expected: dict[str, Any]) -> list[str]:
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
                problems.append(f"{name} {variant}: {count}/{total} {label}")
        if extra:
            problems.append(f"{name} {variant}: {extra} unexpected case(s)")
    return problems


def _full_diffs(name: str, stored: dict[str, Any], expected: dict[str, Any]) -> list[Diff]:
    """Return ``(case_id, problem line)`` for every differing (variant, case) of an open dataset."""
    problems: list[Diff] = []
    old, new = stored.get("records", {}), expected["records"]
    for variant in sorted(set(old) | set(new)):
        old_cases, new_cases = old.get(variant, {}), new.get(variant, {})
        for cid in sorted(set(old_cases) | set(new_cases)):
            if cid not in old_cases or cid not in new_cases:
                state = "unexpected" if cid not in old_cases else "missing"
                problems.append((cid, f"{name} {variant} {cid}: {state}"))
                continue
            where = first_diff(old_cases[cid], new_cases[cid])
            if where is not None:
                problems.append((cid, f"{name} {variant} {cid}: differs at {where}"))
    return problems


def _changed_digest_ids(stored: dict[str, Any], expected: dict[str, Any]) -> set[str]:
    old, new = stored.get("digests", {}), expected["digests"]
    changed: set[str] = set()
    for variant in set(old) | set(new):
        golden, fresh = old.get(variant, {}), new.get(variant, {})
        for cid in set(golden) | set(fresh):
            if golden.get(cid) != fresh.get(cid):
                changed.add(cid)
    return changed


def _strict_problems(name: str, stored: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    if is_hash_only(name):
        return _hash_only_problems(name, stored, expected)
    return [line for _, line in _full_diffs(name, stored, expected)]


def _allowed_problems(
    name: str, stored: dict[str, Any], expected: dict[str, Any], allow: Allowance
) -> tuple[list[str], bool]:
    """Check drift against a declared allowance; return (problems, any case changed)."""
    if is_hash_only(name):
        changed = len(_changed_digest_ids(stored, expected))
        if changed > allow.max_changed:
            msg = f"{name}: changed={changed}, max_changed={allow.max_changed} exceeds allowance"
            return [msg], True
        return [], changed > 0
    diffs = _full_diffs(name, stored, expected)
    changed_ids = {cid for cid, _ in diffs}
    problems = [line for cid, line in diffs if cid not in allow.case_ids]
    problems.extend(
        f"{name} {cid}: declared in allow-diff but unchanged"
        for cid in sorted(allow.case_ids - changed_ids)
    )
    return problems, bool(changed_ids)


def _entry_fields(entry: Any, allowed: frozenset[str], where: str) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ManifestError(f"{where}: entry must be an object")
    unsupported = sorted(set(entry) - allowed)
    if unsupported:
        raise ManifestError(f"{where}: unsupported keys {unsupported}")
    for key in ("rule", "reason"):
        value = entry.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ManifestError(f"{where}: '{key}' must be a non-empty string")
    return entry


def _parse_hidden(name: str, entry: Any) -> Allowance:
    where = f"allow-diff {name}"
    if isinstance(entry, dict) and "case_ids" in entry:
        raise ManifestError(f"{where}: 'case_ids' is forbidden for a hash-only dataset")
    limit = _entry_fields(entry, _HIDDEN_KEYS, where).get("max_changed")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ManifestError(f"{where}: 'max_changed' must be an integer >= 0")
    return Allowance(max_changed=limit)


def _literal_case_ids(raw: Any, where: str) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise ManifestError(f"{where}: 'case_ids' must be a non-empty list")
    for cid in raw:
        if not isinstance(cid, str) or not cid.strip() or _WILDCARD_CHARS & set(cid):
            raise ManifestError(f"{where}: case id {cid!r} must be a literal id (no glob/regex)")
    return raw


def _parse_open(name: str, groups: Any) -> Allowance:
    where = f"allow-diff {name}"
    if not isinstance(groups, list) or not groups:
        raise ManifestError(f"{where}: expected a non-empty list of rule groups")
    seen: set[str] = set()
    for index, group in enumerate(groups):
        group_where = f"{where}[{index}]"
        fields = _entry_fields(group, _OPEN_GROUP_KEYS, group_where)
        for cid in _literal_case_ids(fields.get("case_ids"), group_where):
            if cid in seen:
                raise ManifestError(f"{group_where}: duplicate case id {cid!r}")
            seen.add(cid)
    return Allowance(case_ids=frozenset(seen))


def load_allow_manifest(path: Path) -> dict[str, Allowance]:
    """Parse ``{"datasets": {name: [rule groups] | {rule, reason, max_changed}}}`` strictly."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"allow-diff manifest unreadable: {exc}") from exc
    datasets = data.get("datasets") if isinstance(data, dict) else None
    if not isinstance(datasets, dict) or set(data) != {"datasets"}:
        raise ManifestError('allow-diff manifest must be {"datasets": {...}}')
    return {
        name: _parse_hidden(name, entry) if is_hash_only(name) else _parse_open(name, entry)
        for name, entry in datasets.items()
    }


def verify_dataset(
    name: str, records: Records, golden_dir: Path, allow: Allowance | None = None
) -> list[str]:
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
    if allow is None:
        found, changed = _strict_problems(name, stored, expected), False
    else:
        found, changed = _allowed_problems(name, stored, expected, allow)
    problems.extend(found)
    if not problems and not changed and raw != dump_bytes(expected):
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
    parser.add_argument(
        "--allow-diff",
        type=Path,
        metavar="MANIFEST",
        help="With --verify: JSON manifest of pre-declared golden changes.",
    )
    args = parser.parse_args(argv)
    if args.allow_diff is not None and not args.verify:
        parser.error("--allow-diff requires --verify")
    return args


def main(argv: Sequence[str] | None = None, *, collect: Collector = collect_dataset) -> int:
    args = _parse_args(argv)
    allowances: dict[str, Allowance] = {}
    if args.allow_diff is not None:
        try:
            allowances = load_allow_manifest(args.allow_diff)
        except ManifestError as exc:
            print(f"ALLOW-DIFF INVALID: {exc}", file=sys.stderr)
            return 1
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
        problems = verify_dataset(name, records, args.golden_dir, allowances.get(name))
        failed = failed or bool(problems)
        print("\n".join(problems) if problems else f"golden OK: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
