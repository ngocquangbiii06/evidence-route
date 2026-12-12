"""G1 offline equivalence golden harness: record or verify M_v2/K_v2/S_v2 outputs (0 LLM calls).

``dev`` and ``dev_tune`` keep full canonical JSON under ``tests/golden/``. Sealed ``*_check`` sets
keep only per-variant record digests keyed by ``blind_key`` (no case ids) and print only counts.

``--allow-diff <manifest>`` accepts pre-declared golden changes: open datasets list literal
``case_ids`` per business rule (undeclared or declared-but-unchanged cases fail); hash-only
``*_check`` datasets accept only a ``max_changed`` count and never print case identifiers.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import _golden_common as common

DATASETS: tuple[str, ...] = ("dev", "dev_tune", "dev_check", "dev_v3_check")
GOLDEN_DIR = common.REPO_ROOT / "tests" / "golden"

Records = dict[str, dict[str, Any]]
Collector = Callable[[str], Records]
Diff = tuple[str, str]
Payload = dict[str, Any]

_WILDCARD_CHARS = frozenset("*?[]{}()|^$\\+")
_OPEN_GROUP_KEYS = frozenset({"rule", "reason", "case_ids"})
_HIDDEN_KEYS = frozenset({"rule", "reason", "max_changed"})


class ManifestError(ValueError):
    """An ``--allow-diff`` manifest violates its schema."""


class SealedCollectError(RuntimeError):
    """Loading or running a hash-only dataset failed; carries no case data."""


@dataclass(frozen=True)
class Allowance:
    """Declared golden drift for one dataset: literal case ids (open) or a count (hash-only)."""

    case_ids: frozenset[str] = frozenset()
    max_changed: int = 0


def is_hash_only(name: str) -> bool:
    return name.endswith("_check")


def blind_key(name: str, case_id: str) -> str:
    return hashlib.sha256(f"{name}:{case_id}".encode()).hexdigest()[:16]


def golden_path(name: str, golden_dir: Path) -> Path:
    return golden_dir / (f"{name}.sha256.json" if is_hash_only(name) else f"{name}.json")


def build_payload(name: str, records: Records) -> dict[str, Any]:
    base: dict[str, Any] = {"schema_version": common.SCHEMA_VERSION, "dataset": name}
    if is_hash_only(name):
        base["digests"] = {
            variant: {blind_key(name, cid): common.digest_record(rec) for cid, rec in cases.items()}
            for variant, cases in records.items()
        }
    else:
        base["records"] = records
    return base


def write_dataset(name: str, records: Records, golden_dir: Path) -> Path:
    payload = build_payload(name, records)
    if violations := common.find_format_violations(common.dump_bytes(payload)):
        raise ValueError(f"{name}: refusing to write golden ({', '.join(violations)})")
    path = golden_path(name, golden_dir)
    common.write_golden_bytes(path, payload)
    return path


def _digest_drift(name: str, stored: Payload, expected: Payload) -> tuple[list[str], int]:
    """Count-only problem lines and the number of changed blind keys of a hash-only dataset."""
    problems, changed = [], set()
    for variant in sorted(set(stored["digests"]) | set(expected["digests"])):
        golden, fresh = stored["digests"].get(variant, {}), expected["digests"].get(variant, {})
        changed |= {k for k in golden.keys() | fresh.keys() if golden.get(k) != fresh.get(k)}
        counts = (
            (sum(1 for k, d in golden.items() if k in fresh and fresh[k] != d), "mismatched"),
            (sum(1 for k in golden if k not in fresh), "missing"),
        )
        problems += [f"{name} {variant}: {n}/{len(golden)} {label}" for n, label in counts if n]
        extra = len(fresh.keys() - golden.keys())
        problems += [f"{name} {variant}: {extra} unexpected case(s)"] if extra else []
    return problems, len(changed)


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
            elif (where := common.first_diff(old_cases[cid], new_cases[cid])) is not None:
                problems.append((cid, f"{name} {variant} {cid}: differs at {where}"))
    return problems


def _envelope_problems(name: str, stored: Any, expected: dict[str, Any]) -> list[str]:
    body = "digests" if is_hash_only(name) else "records"
    if not isinstance(stored, dict) or set(stored) != set(expected):
        return [f"{name}: golden top-level keys differ"]
    keys = ("schema_version", "dataset")
    found = [f"{name}: golden {k} differs" for k in keys if stored[k] != expected[k]]
    if not isinstance(stored[body], dict) or stored[body].keys() - expected[body].keys():
        found.append(f"{name}: golden variants differ")
        return found
    for v, rows in expected[body].items():
        old = stored[body].get(v)
        if not isinstance(old, dict):
            return [*found, f"{name}: case population differs for {v}"]
        if old.keys() != rows.keys():
            found.append(f"{name}: case population differs for {v}")
    if found and is_hash_only(name):
        found.extend(_digest_drift(name, stored, expected)[0])
    return found


def _drift_problems(
    name: str, stored: dict[str, Any], expected: dict[str, Any], allow: Allowance | None
) -> tuple[list[str], bool]:
    """Problems against the golden (strict, or within a declared allowance); any case changed."""
    if is_hash_only(name):
        problems, changed = _digest_drift(name, stored, expected)
        if allow is None:
            return problems, False
        over = changed > allow.max_changed
        msg = f"{name}: changed={changed}, max_changed={allow.max_changed} exceeds allowance"
        return [msg] if over else [], changed > 0
    diffs = _full_diffs(name, stored, expected)
    if allow is None:
        return [line for _, line in diffs], False
    changed_ids = {cid for cid, _ in diffs}
    problems = [line for cid, line in diffs if cid not in allow.case_ids]
    unchanged = sorted(allow.case_ids - changed_ids)
    problems += [f"{name} {cid}: declared in allow-diff but unchanged" for cid in unchanged]
    return problems, bool(changed_ids)


def _entry_fields(entry: Any, allowed: frozenset[str], where: str) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ManifestError(f"{where}: entry must be an object")
    if unsupported := sorted(set(entry) - allowed):
        raise ManifestError(f"{where}: unsupported keys {unsupported}")
    for key in ("rule", "reason"):
        if not isinstance(entry.get(key), str) or not entry[key].strip():
            raise ManifestError(f"{where}: '{key}' must be a non-empty string")
    return entry


def _parse_hidden(name: str, entry: Any) -> Allowance:
    where = f"allow-diff {name} (hash-only: no case_ids)"
    limit = _entry_fields(entry, _HIDDEN_KEYS, where).get("max_changed")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ManifestError(f"{where}: 'max_changed' must be an integer >= 0")
    return Allowance(max_changed=limit)


def _parse_open(name: str, groups: Any) -> Allowance:
    if not isinstance(groups, list) or not groups:
        raise ManifestError(f"allow-diff {name}: expected a non-empty list of rule groups")
    seen: set[str] = set()
    for index, group in enumerate(groups):
        where = f"allow-diff {name}[{index}]"
        raw = _entry_fields(group, _OPEN_GROUP_KEYS, where).get("case_ids")
        if not isinstance(raw, list) or not raw:
            raise ManifestError(f"{where}: 'case_ids' must be a non-empty list")
        for cid in raw:
            if not isinstance(cid, str) or not cid.strip() or _WILDCARD_CHARS & set(cid):
                raise ManifestError(
                    f"{where}: case id {cid!r} must be a literal id (no glob/regex)"
                )
            if cid in seen:
                raise ManifestError(f"{where}: duplicate case id {cid!r}")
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
    if unknown := sorted(set(datasets) - set(DATASETS)):
        raise ManifestError(f"allow-diff: unknown dataset(s) {unknown}; expected {list(DATASETS)}")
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
    problems = [f"{name}: format violation {kind}" for kind in common.find_format_violations(raw)]
    expected = build_payload(name, records)
    try:
        stored = json.loads(raw)
    except ValueError:
        return [*problems, f"{name}: golden file is not valid JSON"]
    if envelope := _envelope_problems(name, stored, expected):
        return [*problems, *envelope]
    found, changed = _drift_problems(name, stored, expected, allow)
    problems.extend(found)
    if not problems and not changed and raw != common.dump_bytes(expected):
        problems.append(f"{name}: bytes differ from canonical serialization")
    return problems


async def _collect_async(name: str) -> Records:
    from eval.datasets.schema import load_eval_cases
    from evidence_route.orchestrator.engine import build_default_mcp_pool

    cases = load_eval_cases(common.REPO_ROOT / "eval" / "datasets" / f"{name}.jsonl")
    pool = common.RecordingPool(build_default_mcp_pool(mode="offline", record_replay=False))
    out: Records = {variant: {} for variant in common.VARIANTS}
    with common.BoundarySpies() as spies:
        for case in cases:
            for variant in common.VARIANTS:
                out[variant][case.case_id] = await common.run_case(variant, case, pool, spies)
    return out


def collect_dataset(name: str) -> Records:
    common.ensure_repo_importable()
    try:
        return asyncio.run(_collect_async(name))
    except Exception as exc:
        if not is_hash_only(name):
            raise
        raise SealedCollectError(f"{name}: {type(exc).__name__} (details withheld)") from None


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="G1 offline golden harness for M_v2/K_v2/S_v2.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Record goldens from current code.")
    mode.add_argument("--verify", action="store_true", help="Compare current output to goldens.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--golden-dir", type=Path, default=GOLDEN_DIR)
    help_ = "With --verify: JSON manifest of pre-declared golden changes."
    parser.add_argument("--allow-diff", type=Path, metavar="MANIFEST", help=help_)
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
    try:
        fresh = {name: collect(name) for name in args.datasets}
    except SealedCollectError as exc:
        print(f"COLLECT FAILED: {exc}", file=sys.stderr)
        return 1
    if args.write:
        try:
            for name, records in fresh.items():
                print(f"wrote {write_dataset(name, records, args.golden_dir).name}")
        except ValueError as exc:
            print(f"WRITE FAILED: {exc}", file=sys.stderr)
            return 1
        return 0
    res = {n: verify_dataset(n, r, args.golden_dir, allowances.get(n)) for n, r in fresh.items()}
    for name, problems in res.items():
        print("\n".join(problems) if problems else f"golden OK: {name}")
    return 1 if any(res.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
