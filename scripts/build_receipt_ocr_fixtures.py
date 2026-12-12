"""Build and verify precomputed 24-image PP-OCRv5 + AsterNet fixtures (v3.4 W1-B3)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Never

import httpx

from evidence_route.receipt import ocr_contracts as oc
from evidence_route.receipt import ocr_engine as oe

if TYPE_CHECKING:
    from scripts.v34_ocr_metrics import ReceiptOcrBenchmarkCase

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "receipt_ocr_v34"
DEFAULT_MANIFEST = DEFAULT_FIXTURE_DIR / "manifest.jsonl"
DEFAULT_JSONL = DEFAULT_FIXTURE_DIR / "precomputed_ocr.jsonl"
DEFAULT_META = DEFAULT_FIXTURE_DIR / "precomputed_ocr.meta.json"
EXPECTED_CASE_COUNT = 24
_SPEC = oc.DEFAULT_PINNED_PPOCR_V5_MODEL
_ABS_RE = re.compile(
    r"""[A-Za-z]:[\\/]|\\\\[^\\\s]+\\|(?:^|[\s"'=:(])/(?:[A-Za-z_][\w.-]*/)+[\w.-]+"""
)
_Factory = Callable[[], oc.ReceiptOcrEngine]


# fmt: off
class _VerifyError(RuntimeError): ...
def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise _VerifyError(msg)
def _engine_fn(md: Path | None, spec: oc.PinnedOcrModelSpec, fn: _Factory | None) -> _Factory:
    return fn or (lambda: oe.OnnxPpOcrEngine.from_local_dir(md, spec=spec, intra_op_threads=1))
# fmt: on


def _failure_code(exc: Exception) -> str:
    if isinstance(exc, OSError):
        return "IO_ERROR"
    if isinstance(exc, ValueError):
        return "VALIDATION_ERROR"
    if isinstance(exc, oc.ReceiptOcrError):
        return "OCR_INTEGRITY_ERROR"
    if isinstance(exc, httpx.HTTPError):
        return "HTTP_ERROR"
    if isinstance(exc, _VerifyError):
        for code in (
            "REBUILD_MISMATCH",
            "REBUILD_NONDETERMINISTIC",
            "MANIFEST_KEY_MISMATCH",
            "IMAGE_HASH_MISMATCH",
            "ABSOLUTE_PATH",
        ):
            if exc.args == (code,):
                return code
    return "SNAPSHOT_INVALID"


def _run(label: str, action: Callable[[], str]) -> int:
    try:
        print(f"{label} ok: {action()}")
    except Exception as exc:
        print(f"op={label} code={_failure_code(exc)}", file=sys.stderr)
        return 1
    return 0


def _safe_child(base_dir: Path, relpath: str, *, must_exist: bool) -> Path:
    _req(oc.is_safe_relpath(relpath), f"unsafe_relpath:{relpath}")
    base_res, cur = base_dir.resolve(), base_dir
    for part in relpath.split("/"):
        cur = cur / part
        _req(not cur.is_symlink(), f"symlink_disallowed:{relpath}")
    res = cur.resolve()
    _req(res.is_relative_to(base_res), f"path_escape:{relpath}")
    _req(not must_exist or res.is_file(), f"missing_file:{relpath}")
    return res


def _load_verified_images(
    manifest: Path, expected_count: int | None
) -> tuple[bytes, list[tuple[ReceiptOcrBenchmarkCase, bytes]]]:
    _req(manifest.is_file(), "manifest_missing")
    raw = manifest.read_bytes()
    if expected_count == EXPECTED_CASE_COUNT and manifest != DEFAULT_MANIFEST:
        _req(raw == DEFAULT_MANIFEST.read_bytes(), "unapproved_manifest")
    _req(not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw, "manifest_invalid_encoding")
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.v34_ocr_metrics import load_receipt_ocr_cases

    cases = load_receipt_ocr_cases(manifest)
    _req(expected_count in (None, len(cases)), f"manifest_case_count:{len(cases)}")
    pairs: list[tuple[ReceiptOcrBenchmarkCase, bytes]] = []
    for case in sorted(cases, key=lambda c: c.image_sha256):
        img = _safe_child(manifest.parent, case.image_relpath, must_exist=True).read_bytes()
        _req(_sha256(img) == case.image_sha256, "IMAGE_HASH_MISMATCH")
        pairs.append((case, img))
    return raw, pairs


def _render_snapshot(
    manifest: Path, engine: oc.ReceiptOcrEngine, expected_count: int | None
) -> tuple[bytes, oc.PrecomputedOcrFixtureMeta, bytes]:
    manifest_bytes, pairs = _load_verified_images(manifest, expected_count)
    fp, rows = engine.fingerprint, []
    for case, img in pairs:
        tr = engine.recognize_image(img, receipt_id=case.receipt_id)
        _req(tr.image_sha256 == case.image_sha256, f"transcript_sha_mismatch:{case.case_id}")
        _req(tr.ocr_fingerprint_id == fp.fingerprint_id, f"transcript_fp_mismatch:{case.case_id}")
        dumped = tr.model_dump(mode="json")
        rows.append(json.dumps(dumped, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    j_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    hashes_sha = _sha256("\n".join(c.image_sha256 for c, _ in pairs).encode("utf-8"))
    meta = oc.PrecomputedOcrFixtureMeta(
        schema_version="v3.4", fingerprint=fp, image_count=len(pairs),
        transcripts_jsonl_sha256=_sha256(j_bytes), image_hashes_sha256=hashes_sha,
        manifest_sha256=_sha256(manifest_bytes),
    )  # fmt: skip
    m_bytes = (json.dumps(meta.model_dump(mode="json"), indent=2, sort_keys=True) + "\n").encode()
    return j_bytes, meta, m_bytes


def _download_verified(client: httpx.Client, url: str, dest: Path, expected_sha: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path, hasher = dest.with_name(f"{dest.name}.part"), hashlib.sha256()
    try:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as handle:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    hasher.update(chunk)
                    handle.write(chunk)
        _req(hasher.hexdigest() == expected_sha, f"download_sha256_mismatch:{dest.name}")
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _check_paths(value: object) -> None:
    if isinstance(value, str):
        _req(not _ABS_RE.search(value), "ABSOLUTE_PATH")
    elif isinstance(value, dict):
        for item in value.values():
            _check_paths(item)
    elif isinstance(value, list):
        for item in value:
            _check_paths(item)


def verify_candidate_snapshot(
    manifest: Path, j_raw: bytes, m_raw: bytes, spec: oc.PinnedOcrModelSpec, count: int | None
) -> None:
    manifest_bytes, pairs = _load_verified_images(manifest, count)
    _req(b"\r" not in j_raw and b"\r" not in m_raw, "crlf_disallowed")
    meta = oc.PrecomputedOcrFixtureMeta.model_validate_json(m_raw)
    _check_paths(meta.model_dump(mode="json"))
    _req(meta.fingerprint == spec.fingerprint, "fingerprint_mismatch")
    _req(meta.manifest_sha256 == _sha256(manifest_bytes), "manifest_sha256_mismatch")
    _req(meta.transcripts_jsonl_sha256 == _sha256(j_raw), "snapshot_sha256_mismatch")
    hashes: list[str] = []
    for line in j_raw.decode("utf-8").splitlines():
        row = oc.OcrPageTranscript.model_validate_json(line)
        _check_paths(row.model_dump(mode="json"))
        _req(row.ocr_fingerprint_id == spec.fingerprint.fingerprint_id, "row_fp_mismatch")
        hashes.append(row.image_sha256)
    approved = [case.image_sha256 for case, _ in pairs]
    _req(sorted(hashes) == approved, "MANIFEST_KEY_MISMATCH")
    _req(meta.image_count == len(approved), "image_count_mismatch")
    _req(meta.image_hashes_sha256 == _sha256("\n".join(approved).encode()), "image_hashes_mismatch")


def _check_committed(
    manifest: Path, jsonl: Path, meta_p: Path, spec: oc.PinnedOcrModelSpec, count: int | None
) -> None:
    verify_candidate_snapshot(manifest, jsonl.read_bytes(), meta_p.read_bytes(), spec, count)


def bootstrap_model(model_dir: Path | None = None, *, spec: oc.PinnedOcrModelSpec = _SPEC) -> int:
    """Download missing pinned OCR ONNX artifacts and verify SHA-256 digests."""
    fp = spec.fingerprint

    def _do() -> str:
        target = oe.resolve_default_ocr_model_dir() if model_dir is None else Path(model_dir)
        target.mkdir(parents=True, exist_ok=True)
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            for tag in ("det", "rec", "charset"):
                rel, url = getattr(fp, f"{tag}_relpath"), getattr(spec, f"{tag}_url")
                sha, dest = getattr(fp, f"{tag}_sha256"), _safe_child(target, rel, must_exist=False)
                if not dest.is_file():
                    _download_verified(client, url, dest, sha)
                else:
                    _req(_sha256(dest.read_bytes()) == sha, f"model_sha256_mismatch:{tag}")
        return "3 verified artifacts"

    return _run("bootstrap", _do)


def verify_committed(
    manifest: Path = DEFAULT_MANIFEST, jsonl: Path = DEFAULT_JSONL, meta: Path = DEFAULT_META,
    *, spec: oc.PinnedOcrModelSpec = _SPEC, expected_case_count: int | None = EXPECTED_CASE_COUNT,
) -> int:  # fmt: skip
    """Check the synthetic test/CI-only R08 three-way replay baseline.

    Require one row per approved image hash in tests/fixtures/receipt_ocr_v34/manifest.jsonl
    (24 images). Production LocalOcrReceiptBackend never consumes this fixture.
    """
    return _run(
        "verify_committed",
        lambda: _check_committed(manifest, jsonl, meta, spec, expected_case_count) or "verified",
    )


def build_precomputed_ocr(
    manifest: Path = DEFAULT_MANIFEST, jsonl: Path = DEFAULT_JSONL, meta: Path = DEFAULT_META, *,
    model_dir: Path | None = None, spec: oc.PinnedOcrModelSpec = _SPEC,
    expected_case_count: int | None = EXPECTED_CASE_COUNT, engine_factory: _Factory | None = None,
) -> int:  # fmt: skip
    """Build deterministic precomputed_ocr.{jsonl,meta.json} from pinned ONNX OCR models."""
    factory = _engine_fn(model_dir, spec, engine_factory)

    def _do() -> str:
        j_bytes, meta_obj, m_bytes = _render_snapshot(manifest, factory(), expected_case_count)
        verify_candidate_snapshot(manifest, j_bytes, m_bytes, spec, expected_case_count)
        for out, data in ((jsonl, j_bytes), (meta, m_bytes)):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
        _check_committed(manifest, jsonl, meta, spec, expected_case_count)
        return f"{meta_obj.image_count} images, sha256={meta_obj.transcripts_jsonl_sha256[:12]}"

    return _run("build", _do)


build_fixtures = build_precomputed_ocr


def verify_rebuild(
    manifest: Path = DEFAULT_MANIFEST, jsonl: Path = DEFAULT_JSONL, meta: Path = DEFAULT_META, *,
    model_dir: Path | None = None, spec: oc.PinnedOcrModelSpec = _SPEC,
    expected_case_count: int | None = EXPECTED_CASE_COUNT, engine_factory: _Factory | None = None,
) -> int:  # fmt: skip
    """Enforce 3-way determinism (R08): run_1 == run_2 == committed jsonl and meta."""
    factory = _engine_fn(model_dir, spec, engine_factory)

    def _do() -> str:
        _check_committed(manifest, jsonl, meta, spec, expected_case_count)
        r1_j, r1_m, _ = _render_snapshot(manifest, factory(), expected_case_count)
        r2_j, r2_m, _ = _render_snapshot(manifest, factory(), expected_case_count)
        committed_m = oc.PrecomputedOcrFixtureMeta.model_validate_json(meta.read_bytes())
        _req(r1_j == r2_j, "REBUILD_NONDETERMINISTIC")
        _req(r1_j == jsonl.read_bytes(), "REBUILD_MISMATCH")
        _req(r1_m == r2_m and r1_m == committed_m, "REBUILD_MISMATCH")
        return f"3-way match ({r1_m.image_count} images)"

    return _run("verify_rebuild", _do)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise ValueError("invalid_arguments")


def main(argv: list[str] | None = None) -> int:
    p = _Parser(description=__doc__)
    grp = p.add_mutually_exclusive_group(required=True)
    for flag in ("--bootstrap-model", "--build", "--verify-rebuild", "--verify-committed"):
        grp.add_argument(flag, action="store_true")
    for opt, dft in (
        ("--model-dir", None), ("--manifest", DEFAULT_MANIFEST),
        ("--out-jsonl", DEFAULT_JSONL), ("--out-meta", DEFAULT_META),
    ):  # fmt: skip
        p.add_argument(opt, type=Path, default=dft)
    op = "cli"
    try:
        a = p.parse_args(argv)
        if a.bootstrap_model:
            op = "bootstrap"
            return bootstrap_model(a.model_dir)
        if a.build:
            op = "build"
            return build_precomputed_ocr(a.manifest, a.out_jsonl, a.out_meta, model_dir=a.model_dir)
        if a.verify_rebuild:
            op = "verify_rebuild"
            return verify_rebuild(a.manifest, a.out_jsonl, a.out_meta, model_dir=a.model_dir)
        op = "verify_committed"
        return verify_committed(a.manifest, a.out_jsonl, a.out_meta)
    except Exception as exc:
        print(f"op={op} code={_failure_code(exc)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
