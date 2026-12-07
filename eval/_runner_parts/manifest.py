"""SHA-256 dataset and sealed manifest verification helpers."""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from eval._runner_parts.config import _REPO_ROOT

_SHA256_CHUNK_SIZE = 65_536
_BARE_SHA256_RE = re.compile(r"^(?P<digest>[0-9a-fA-F]{64})\Z")
_SHA256SUM_LINE_RE = re.compile(r"^(?P<digest>[0-9a-fA-F]{64})[ \t]+(?:\*)?(?P<filename>.+?)\Z")


def compute_file_sha256(path: Path) -> str:
    """Compute a chunked streaming SHA-256 lowercase hex digest for a file."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found for SHA-256 verification: {target}")

    digest = hashlib.sha256()
    with target.open("rb") as handle:
        while chunk := handle.read(_SHA256_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _extract_manifest_basename(raw_filename: str) -> str:
    normalized = raw_filename.strip().replace("\\", "/")
    if not normalized or normalized.endswith("/"):
        return ""
    basename = PurePosixPath(normalized).name
    return "" if basename in {"", ".", ".."} else basename


def _resolve_sibling_manifest_target(
    raw_filename: str,
    *,
    dataset_dir: Path,
    manifest_dir: Path,
) -> Path | None:
    normalized = raw_filename.strip().replace("\\", "/")
    rel = PurePosixPath(normalized)
    if rel.is_absolute() or ".." in rel.parts:
        return None

    resolved_dataset_dir = dataset_dir.resolve()
    resolved_manifest_dir = manifest_dir.resolve()
    resolved_manifest_parent = resolved_manifest_dir.parent
    resolved_repo_root = _REPO_ROOT.resolve()
    candidate_pairs = (
        (resolved_dataset_dir, resolved_dataset_dir / Path(*rel.parts)),
        (resolved_manifest_dir, resolved_manifest_dir / Path(*rel.parts)),
        (resolved_manifest_parent, resolved_manifest_parent / Path(*rel.parts)),
        (resolved_repo_root, resolved_repo_root / Path(*rel.parts)),
    )

    seen: set[Path] = set()
    for base_dir, candidate in candidate_pairs:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_relative_to(base_dir) and resolved.is_file():
            return resolved
    return None


def _parse_sha256sum_entries(
    manifest: Path,
    non_empty_lines: Sequence[str],
    target_name: str,
) -> tuple[list[tuple[str, str, str]], int]:
    parsed_entries: list[tuple[str, str, str]] = []
    matched_indices: list[int] = []
    seen_normalized_paths: set[str] = set()

    for line_no, line in enumerate(non_empty_lines, start=1):
        entry_match = _SHA256SUM_LINE_RE.fullmatch(line)
        if entry_match is None:
            raise ValueError(
                f"Invalid SHA-256 manifest syntax in {manifest}:{line_no}: "
                "expected '<64-hex>  <filename>' or a single bare '<64-hex>' digest."
            )
        raw_filename = entry_match.group("filename").strip()
        normalized_path = raw_filename.replace("\\", "/")
        rel_posix = PurePosixPath(normalized_path)
        if rel_posix.is_absolute() or ".." in rel_posix.parts:
            raise ValueError(f"Unsafe path in SHA-256 manifest {manifest}:{line_no}.")
        basename = _extract_manifest_basename(raw_filename)
        if not basename:
            raise ValueError(f"Invalid filename in SHA-256 manifest {manifest}:{line_no}.")
        if normalized_path in seen_normalized_paths:
            raise ValueError(f"Manifest {manifest} contains duplicate entry {raw_filename!r}.")
        seen_normalized_paths.add(normalized_path)
        idx = len(parsed_entries)
        parsed_entries.append((entry_match.group("digest").lower(), raw_filename, basename))
        if basename == target_name:
            matched_indices.append(idx)

    if not matched_indices:
        raise ValueError(
            f"Manifest {manifest} does not contain a matching entry for {target_name!r}."
        )
    if len(matched_indices) > 1:
        raise ValueError(
            f"Manifest {manifest} contains duplicate entries matching {target_name!r}."
        )
    return parsed_entries, matched_indices[0]


def _verify_sibling_manifest_entries(
    parsed_entries: Sequence[tuple[str, str, str]],
    matched_idx: int,
    *,
    target: Path,
    manifest: Path,
) -> None:
    resolved_target = target.resolve()
    for idx, (entry_digest, raw_filename, _basename) in enumerate(parsed_entries):
        if idx == matched_idx:
            continue
        sibling_path = _resolve_sibling_manifest_target(
            raw_filename,
            dataset_dir=target.parent,
            manifest_dir=manifest.parent,
        )
        if sibling_path is None:
            raise FileNotFoundError(
                f"Sealed manifest member {raw_filename!r} listed in {manifest} was not found."
            )
        if sibling_path == resolved_target:
            continue
        sibling_actual = compute_file_sha256(sibling_path)
        if not hmac.compare_digest(sibling_actual, entry_digest):
            raise ValueError(
                f"SHA-256 mismatch for {raw_filename!r}: "
                f"expected {entry_digest}, got {sibling_actual}."
            )


def verify_manifest_sha256(dataset_path: Path, manifest_path: Path) -> str:
    """Verify ``dataset_path`` and any matching sibling package files against a SHA-256 manifest."""
    target = Path(dataset_path)
    manifest = Path(manifest_path)

    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest}")
    if not target.is_file():
        raise FileNotFoundError(f"Dataset file not found: {target}")

    raw_text = manifest.read_text(encoding="utf-8-sig")
    non_empty_lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not non_empty_lines:
        raise ValueError(f"Manifest file {manifest} is empty.")

    bare_match = (
        _BARE_SHA256_RE.fullmatch(non_empty_lines[0]) if len(non_empty_lines) == 1 else None
    )
    if bare_match is not None:
        parsed_entries: list[tuple[str, str, str]] = []
        matched_idx = -1
        expected_digest = bare_match.group("digest").lower()
    else:
        parsed_entries, matched_idx = _parse_sha256sum_entries(
            manifest, non_empty_lines, target.name
        )
        expected_digest = parsed_entries[matched_idx][0]

    actual_digest = compute_file_sha256(target)
    if not hmac.compare_digest(actual_digest, expected_digest):
        raise ValueError(
            f"SHA-256 mismatch for {target.name!r}: "
            f"expected {expected_digest}, got {actual_digest}."
        )

    _verify_sibling_manifest_entries(parsed_entries, matched_idx, target=target, manifest=manifest)
    return actual_digest
