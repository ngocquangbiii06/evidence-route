"""Standalone CLI for sealing and verifying UTF-8/LF SHA-256 test manifests."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_UTF8_BOM = b"\xef\xbb\xbf"
_SHA256SUM_LINE_RE = re.compile(r"^(?P<digest>[0-9a-fA-F]{64})[ \t]+(?:\*)?(?P<filename>.+?)\Z")


@dataclass(frozen=True)
class ManifestEntryReport:
    """Safe metadata summary for one manifest entry (never stores file content)."""

    posix_path: str
    byte_size: int
    line_count: int
    has_bom: bool
    has_crlf: bool
    sha256: str
    normalized: bool = False


def _configure_utf8_stdio() -> None:
    """Reconfigure stdout and stderr to UTF-8 for Windows PowerShell safety."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                continue


def _validate_utf8_bytes(raw: bytes, label: str) -> None:
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label}: invalid UTF-8 byte sequence at offset {exc.start}.") from None


def _count_lines(raw: bytes) -> int:
    if not raw:
        return 0
    return raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1)


def _normalize_bytes_utf8_lf(raw: bytes, label: str) -> bytes:
    cleaned = raw[len(_UTF8_BOM) :] if raw.startswith(_UTF8_BOM) else raw
    cleaned = cleaned.replace(b"\r\n", b"\n")
    _validate_utf8_bytes(cleaned, label)
    return cleaned


def _format_manifest_posix_path(file_path: Path, *, base_dir: Path) -> str:
    resolved_file = file_path.resolve()
    resolved_base = base_dir.resolve()
    if resolved_file.is_relative_to(resolved_base):
        return resolved_file.relative_to(resolved_base).as_posix()
    resolved_cwd = Path.cwd().resolve()
    if resolved_file.is_relative_to(resolved_cwd):
        return resolved_file.relative_to(resolved_cwd).as_posix()
    return resolved_file.name


def _resolve_manifest_entry_path(raw_filename: str, *, base_dir: Path) -> Path:
    normalized = raw_filename.strip().replace("\\", "/")
    rel = PurePosixPath(normalized)
    if not normalized or rel.is_absolute() or ".." in rel.parts or rel.name in {"", ".", ".."}:
        raise ValueError(f"Unsafe or invalid path in manifest: {raw_filename!r}.")

    resolved_base = base_dir.resolve()
    candidate_base = (resolved_base / Path(*rel.parts)).resolve()
    if candidate_base.is_relative_to(resolved_base) and candidate_base.is_file():
        return candidate_base

    resolved_cwd = Path.cwd().resolve()
    candidate_cwd = (resolved_cwd / Path(*rel.parts)).resolve()
    if candidate_cwd.is_relative_to(resolved_cwd) and candidate_cwd.is_file():
        return candidate_cwd

    raise FileNotFoundError(
        f"Manifest entry {raw_filename!r} not found under {resolved_base} or {resolved_cwd}."
    )


def _inspect_and_optionally_normalize(
    file_path: Path,
    *,
    posix_path: str,
    normalize_lf: bool,
) -> ManifestEntryReport:
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    raw = file_path.read_bytes()
    has_bom = raw.startswith(_UTF8_BOM)
    has_crlf = b"\r\n" in raw
    normalized = False

    if normalize_lf:
        cleaned = _normalize_bytes_utf8_lf(raw, posix_path)
        if cleaned != raw:
            file_path.write_bytes(cleaned)
            raw = cleaned
            has_bom = False
            has_crlf = False
            normalized = True
    else:
        _validate_utf8_bytes(raw, posix_path)
        problems: list[str] = []
        if has_bom:
            problems.append("UTF-8 BOM")
        if has_crlf:
            problems.append("CRLF line endings")
        if problems:
            joined = " and ".join(problems)
            raise ValueError(
                f"{posix_path}: rejected due to {joined}; pass --normalize-lf to convert "
                "to UTF-8 without BOM + LF."
            )

    digest = hashlib.sha256(raw).hexdigest().lower()
    return ManifestEntryReport(
        posix_path=posix_path,
        byte_size=len(raw),
        line_count=_count_lines(raw),
        has_bom=has_bom,
        has_crlf=has_crlf,
        sha256=digest,
        normalized=normalized,
    )


def seal_manifest(
    manifest_path: Path,
    files: Sequence[Path],
    *,
    normalize_lf: bool = False,
    base_dir: Path | None = None,
) -> list[ManifestEntryReport]:
    """Validate/seal files and write a UTF-8 (no BOM) + LF ``sha256sum`` manifest."""
    if not files:
        raise ValueError("--seal requires at least one file path.")

    resolved_manifest = Path(manifest_path)
    resolved_base = (
        Path(base_dir).resolve() if base_dir is not None else resolved_manifest.resolve().parent
    )

    reports: list[ManifestEntryReport] = []
    seen_entries: set[str] = set()
    for raw_path in files:
        target = Path(raw_path)
        posix_path = _format_manifest_posix_path(target, base_dir=resolved_base)
        if posix_path in seen_entries:
            raise ValueError(f"Duplicate manifest entry {posix_path!r}.")
        seen_entries.add(posix_path)
        reports.append(
            _inspect_and_optionally_normalize(
                target,
                posix_path=posix_path,
                normalize_lf=normalize_lf,
            )
        )

    manifest_lines = [f"{entry.sha256}  {entry.posix_path}\n" for entry in reports]
    manifest_bytes = "".join(manifest_lines).encode("utf-8")
    resolved_manifest.parent.mkdir(parents=True, exist_ok=True)
    resolved_manifest.write_bytes(manifest_bytes)
    return reports


def check_manifest(
    manifest_path: Path,
    *,
    base_dir: Path | None = None,
) -> list[ManifestEntryReport]:
    """Verify every listed file in a sealed manifest exists, is UTF-8/LF, and matches SHA-256."""
    manifest = Path(manifest_path)
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest}")

    raw_manifest = manifest.read_bytes()
    if raw_manifest.startswith(_UTF8_BOM):
        raise ValueError(f"{manifest.name}: manifest file contains forbidden UTF-8 BOM.")
    if b"\r\n" in raw_manifest:
        raise ValueError(f"{manifest.name}: manifest file contains forbidden CRLF line endings.")
    _validate_utf8_bytes(raw_manifest, manifest.name)

    text = raw_manifest.decode("utf-8")
    non_empty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not non_empty_lines:
        raise ValueError(f"{manifest.name}: manifest file is empty.")

    resolved_base = Path(base_dir).resolve() if base_dir is not None else manifest.resolve().parent

    reports: list[ManifestEntryReport] = []
    seen_entries: set[str] = set()
    for line_no, line in enumerate(non_empty_lines, start=1):
        match = _SHA256SUM_LINE_RE.fullmatch(line)
        if match is None:
            raise ValueError(
                f"{manifest.name}:{line_no}: invalid sha256sum syntax; "
                "expected '<64-hex>  <posix_path>'."
            )
        expected_digest = match.group("digest").lower()
        raw_filename = match.group("filename").strip()
        normalized_name = raw_filename.replace("\\", "/")
        if normalized_name in seen_entries:
            raise ValueError(f"{manifest.name}:{line_no}: duplicate entry {normalized_name!r}.")
        seen_entries.add(normalized_name)

        target_path = _resolve_manifest_entry_path(raw_filename, base_dir=resolved_base)
        entry = _inspect_and_optionally_normalize(
            target_path,
            posix_path=normalized_name,
            normalize_lf=False,
        )
        if not hmac.compare_digest(entry.sha256, expected_digest):
            raise ValueError(
                f"{normalized_name}: SHA-256 mismatch "
                f"(expected {expected_digest}, got {entry.sha256})."
            )
        reports.append(entry)

    return reports


def _format_entry_line(entry: ManifestEntryReport) -> str:
    enc_status = "utf-8/LF"
    if entry.has_bom or entry.has_crlf:
        flags = [f for f, flag in (("BOM", entry.has_bom), ("CRLF", entry.has_crlf)) if flag]
        enc_status = "+".join(flags)
    norm_note = " [normalized]" if entry.normalized else ""
    return (
        f"OK  {entry.posix_path}  bytes={entry.byte_size}  lines={entry.line_count}  "
        f"encoding={enc_status}{norm_note}  sha256={entry.sha256}"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/seal_test_manifest.py",
        description=(
            "Seal or verify test package files as UTF-8 (no BOM) + LF with SHA-256 digests. "
            "Never prints file contents."
        ),
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--seal",
        action="store_true",
        help="Compute SHA-256 digests for <files...> and write --manifest.",
    )
    mode_group.add_argument(
        "--check",
        action="store_true",
        help="Verify every entry in --manifest exists, is UTF-8/LF, and matches SHA-256.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to the SHA-256 manifest file.",
    )
    parser.add_argument(
        "--normalize-lf",
        action="store_true",
        help="Strip UTF-8 BOM and convert CRLF to LF before sealing (only valid with --seal).",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Optional base directory for relative POSIX paths (default: manifest parent dir).",
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Files to seal when using --seal.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for sealing and checking test manifests."""
    _configure_utf8_stdio()
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.seal:
            reports = seal_manifest(
                args.manifest,
                args.files,
                normalize_lf=bool(args.normalize_lf),
                base_dir=args.base_dir,
            )
            for entry in reports:
                print(_format_entry_line(entry))
            print(f"SEALED {len(reports)} file(s) -> {args.manifest.as_posix()}")
            return 0

        if args.normalize_lf:
            raise ValueError("--normalize-lf cannot be used with --check.")
        if args.files:
            raise ValueError("--check does not accept positional file arguments.")

        reports = check_manifest(args.manifest, base_dir=args.base_dir)
        for entry in reports:
            print(_format_entry_line(entry))
        print(f"CHECK PASSED: {len(reports)} file(s) verified from {args.manifest.as_posix()}")
        return 0
    except Exception as exc:
        print(f"MANIFEST ERROR: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "ManifestEntryReport",
    "_configure_utf8_stdio",
    "check_manifest",
    "main",
    "seal_manifest",
]


if __name__ == "__main__":
    raise SystemExit(main())
