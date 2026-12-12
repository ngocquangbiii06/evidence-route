"""Air-gapped local OCR receipt backend, config resolver, and polygon-masked cropper (v3.4)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar, Token
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw
from pydantic import ValidationError

from evidence_route.contracts import EvidenceItem, ToolResult
from evidence_route.receipt import ocr_contracts as _oc
from evidence_route.receipt.ocr_engine import OnnxPpOcrEngine, _decode_and_normalize_image_bytes
from evidence_route.receipt.ocr_grounding import extract_and_ground_receipt
from evidence_route.receipt.verify import RECEIPT_SOURCE_VERSION, verify_and_build_receipt_result

# fmt: off
_IMAGE_EXTS, _MASK_BG_RGB, _STAGED_LIMIT = (".png", ".jpg", ".jpeg"), (243, 244, 246), 32
_MAX_PAD_PX = next((int(v) for m in _oc.ReceiptOcrConfig.model_fields["crop_padding_px"].metadata
    if isinstance(v := getattr(m, "le", None), int)), 32)
_StageVal = bytes | ToolResult
_StageBox = dict[tuple[int, str], _StageVal]
_UNSET: Any = object()
_CALL_STAGE: ContextVar[_StageBox | None] = ContextVar("receipt_ocr_call_stage", default=None)
def open_call_stage_scope() -> Token[_StageBox | None]:
    return _CALL_STAGE.set({})
def close_call_stage_scope(tok: Token[_StageBox | None]) -> None:
    _CALL_STAGE.reset(tok)
def current_call_stage() -> _StageBox | None:
    return _CALL_STAGE.get()
def _is_valid_receipt_id(rid: Any) -> bool:
    s = rid if isinstance(rid, str) and len(rid) == 5 and rid[0] == "r" else ""
    return bool(s) and all("0" <= c <= "9" for c in s[1:])
def _status_res(rid: str, status: Literal["error", "insufficient"], warning: str) -> ToolResult:
    return ToolResult(status=status, evidence=[], data={"receipt_id": rid}, warnings=[warning])
def _config_sha12(cfg: _oc.ReceiptOcrConfig) -> str:
    raw = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
def resolve_default_receipt_images_dir() -> Path | None:
    raw = os.environ.get(_oc.ENV_RECEIPT_IMAGES_DIR, "").strip()
    return Path(raw).expanduser().resolve() if raw else None
# fmt: on


def resolve_receipt_runtime_config(
    *,
    receipt_backend_mode: str | None = None,
    receipt_images_dir: Path | None = None,
    receipt_ocr_engine: _oc.ReceiptOcrEngine | None = None,
    live_image_enabled: bool = False,
    live_api_url: str | None = None,
) -> tuple[_oc.ReceiptBackendMode, Path | None]:
    """Resolve receipt backend mode and images dir while enforcing air-gap exclusions."""
    env_mode = os.environ.get(_oc.ENV_RECEIPT_BACKEND_MODE, "").strip()
    raw = receipt_backend_mode.strip() if receipt_backend_mode is not None else env_mode
    raw = raw or ("fixture_json" if receipt_backend_mode is None else "")
    if raw != "fixture_json" and raw != "local_ocr":
        raise ValueError("Invalid receipt_backend_mode; expected fixture_json or local_ocr.")
    mode: _oc.ReceiptBackendMode = "local_ocr" if raw == "local_ocr" else "fixture_json"
    live_url = (live_api_url or "").strip() or (os.environ.get("VIRECEIPT_API_URL") or "").strip()
    if (mode == "local_ocr" or receipt_ocr_engine is not None) and (
        live_image_enabled or bool(live_url)
    ):
        raise ValueError("local_ocr backend cannot be combined with live image API settings.")
    return mode, receipt_images_dir or resolve_default_receipt_images_dir()


# fmt: off
def _match_tr_regions(tr: ToolResult, ver: Mapping[str, set[tuple[str, str, Any]]]
) -> list[tuple[str, dict[str, Any]]]:
    rmap, meta = ((d.get("field_regions"), d.get("image_meta"))
        if isinstance(d := tr.data, Mapping) else (None, None))
    if not isinstance(rmap, Mapping) or not isinstance(meta, Mapping):
        return []
    m_sha, m_fp = meta.get("image_sha256"), meta.get("ocr_fingerprint_id")
    m_w, m_h, val_r = meta.get("image_width"), meta.get("image_height"), _oc.ReceiptFieldRegion
    found: list[tuple[str, dict[str, Any]]] = []
    for eid in {e.evidence_id for e in tr.evidence if e.agent == "receipt" and e.value is not None
        and (e.source_ref, e.source_version, e.value) in ver.get(e.evidence_id, ())}:
        try:
            reg = None if (rv := rmap.get(eid)) is None else val_r.model_validate(rv)
        except ValidationError:
            continue
        if (reg is not None and reg.evidence_id == eid and m_sha == reg.image_sha256
            and m_fp == reg.ocr_fingerprint_id
            and (m_w is None or (type(m_w) is int and m_w == reg.image_width))
            and (m_h is None or (type(m_h) is int and m_h == reg.image_height))):
            found.append((eid, reg.model_dump(mode="json")))
    return found
def extract_verified_field_regions(tool_results: Sequence[ToolResult],
    verified_evidence: Sequence[EvidenceItem], response_status: str) -> dict[str, dict[str, Any]]:
    if response_status != "answered":
        return {}
    ver: dict[str, set[tuple[str, str, Any]]] = {}
    for ev in verified_evidence:
        if ev.agent == "receipt" and ev.value is not None:
            ver.setdefault(ev.evidence_id, set()).add((ev.source_ref, ev.source_version, ev.value))
    out, conflicts = {}, set[str]()
    for tr in tool_results if ver else ():
        for eid, d in _match_tr_regions(tr, ver):
            conflicts.add(eid) if eid in out and out[eid] != d else out.__setitem__(eid, d)
    return {eid: out[eid] for eid in sorted(out) if eid not in conflicts}
def render_masked_evidence_crop(image_bytes: bytes, region: _oc.ReceiptFieldRegion,
    padding_px: int | None = None, *, config: _oc.ReceiptOcrConfig | None = None) -> bytes:
    cfg = config or _oc.ReceiptOcrConfig()
    if not isinstance(image_bytes, bytes) or not 0 < len(image_bytes) <= cfg.max_image_bytes:
        raise _oc.ReceiptImageInputError("image_bytes_out_of_bounds")
    if hashlib.sha256(image_bytes).hexdigest() != region.image_sha256:
        raise _oc.ReceiptOcrIntegrityError("crop_image_sha256_mismatch")
    rgb_arr, w, h, sha256 = _decode_and_normalize_image_bytes(image_bytes, cfg)
    if sha256 != region.image_sha256 or (w, h) != (region.image_width, region.image_height):
        raise _oc.ReceiptOcrIntegrityError("crop_image_sha256_mismatch")
    bg, mask = Image.new("RGB", (w, h), _MASK_BG_RGB), Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon(list(region.polygon), fill=255)
    masked = Image.composite(Image.fromarray(rgb_arr), bg, mask)
    pad = max(0, min(getattr(cfg, "max_crop_padding_px", _MAX_PAD_PX),
                     cfg.crop_padding_px if padding_px is None else padding_px))
    x0, y0, x1, y1 = region.bbox
    cropped = masked.crop((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)))
    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()
def _err_spec(exc: Exception) -> tuple[str, Literal["error", "insufficient"], str]:
    if isinstance(exc, FileNotFoundError):
        return "missing", "insufficient", "receipt_image_not_found"
    if isinstance(exc, _oc.ReceiptImageInputError):
        return "invalid", "error", "RECEIPT_IMAGE_INVALID"
    return ("missing", "error", "RECEIPT_OCR_BACKEND_ERROR" if isinstance(
        exc, (_oc.ReceiptOcrError, OSError)) else "RECEIPT_OCR_BACKEND_FAILED")
# fmt: on


class LocalOcrReceiptBackend:
    """Fail-closed local OCR receipt backend with dynamic cache keying and lazy ONNX init."""

    # fmt: off
    def __init__(self, *, images_root: Path | str | None, allowed_ids: Iterable[str] | None = None,
        model_dir: Path | str | None = None, ocr_engine: _oc.ReceiptOcrEngine | None = None,
        config: _oc.ReceiptOcrConfig | None = None, verify_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._images_root = Path(images_root) if images_root is not None else None
        self._allowed_ids = frozenset() if allowed_ids is None else frozenset(allowed_ids)
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._ocr_engine, self._verify_fn, self._lock = ocr_engine, verify_fn, threading.Lock()
        self._config = config or _oc.ReceiptOcrConfig(backend_mode="local_ocr")
        self._direct_staged: ContextVar[deque[tuple[str, _StageVal]] | None] = ContextVar(
            f"rec_ocr_dir_{id(self)}", default=None)
    @classmethod
    def from_dirs(cls, images_dir: Path | str, model_dir: Path | str | None = None, *,
        allowed_ids: Iterable[str] | None = None, config: _oc.ReceiptOcrConfig | None = None,
        verify_fn: Callable[..., Any] | None = None) -> LocalOcrReceiptBackend:
        return cls(images_root=Path(images_dir), allowed_ids=allowed_ids,
            model_dir=Path(model_dir) if model_dir is not None else None,
            config=config, verify_fn=verify_fn)
    # fmt: on

    def resolve_verified_image_bytes(self, receipt_id: str) -> bytes:
        """Resolve and read ``<receipt_id>.{png,jpg,jpeg}`` under ``images_root`` safely."""
        if not _is_valid_receipt_id(receipt_id):
            raise _oc.ReceiptOcrIntegrityError("invalid_receipt_id")
        if self._images_root is None or not self._images_root.is_dir():
            raise FileNotFoundError("receipt_image_not_found")
        root_res = self._images_root.resolve()
        for ext in _IMAGE_EXTS:
            cand = self._images_root / f"{receipt_id}{ext}"
            if cand.is_symlink():
                raise _oc.ReceiptOcrIntegrityError("receipt_image_symlink_disallowed")
            if not cand.exists():
                continue
            res = cand.resolve()
            if res.parent != root_res:
                raise _oc.ReceiptOcrIntegrityError("receipt_image_path_escape")
            if res.is_file():
                with res.open("rb") as fh:
                    raw = fh.read(self._config.max_image_bytes + 1)
                if not raw or len(raw) > self._config.max_image_bytes:
                    raise _oc.ReceiptImageInputError("image_bytes_out_of_bounds")
                return raw
        raise FileNotFoundError("receipt_image_not_found")

    # fmt: off
    def _put_staged(self, rid: str, entry: _StageVal) -> None:
        if (box := _CALL_STAGE.get()) is not None:
            box[(id(self), rid)] = entry
            return
        if (dq := self._direct_staged.get()) is None:
            self._direct_staged.set(dq := deque(maxlen=_STAGED_LIMIT))
        dq.append((rid, entry))
    def pop_call_staged(self, rid: str) -> _StageVal | None:
        return None if (box := _CALL_STAGE.get()) is None else box.pop((id(self), rid), None)
    def _pop_staged(self, rid: str) -> _StageVal | None:
        if _CALL_STAGE.get() is not None:
            return self.pop_call_staged(rid)
        for i, (k, val) in enumerate(dq := self._direct_staged.get() or ()):
            if k == rid and isinstance(dq, deque):
                del dq[i]
                return val
        return None
    def cache_key_for_call(self, tool: str, args: Mapping[str, Any], *, stage: bool = True) -> str:
        del tool
        eng, sha = self._ocr_engine, "missing"
        fp = eng.fingerprint if eng is not None else _oc.DEFAULT_PINNED_PPOCR_V5_MODEL.fingerprint
        try:
            rid = args.get("receipt_id") if isinstance(args, Mapping) else None
            if isinstance(rid, str) and _is_valid_receipt_id(rid) and rid in self._allowed_ids:
                try:
                    entry: _StageVal = self.resolve_verified_image_bytes(rid)
                    sha = hashlib.sha256(entry).hexdigest()
                except Exception as exc:
                    sha, st, code = _err_spec(exc)
                    entry = _status_res(rid, st, code)
                if stage:
                    self._put_staged(rid, entry)
        except Exception:
            sha = "missing"
        return f"local_ocr:{fp.fingerprint_id[:16]}:{_config_sha12(self._config)}:{sha}"
    def _get_engine(self) -> _oc.ReceiptOcrEngine:
        if self._ocr_engine is None:
            with self._lock:
                if self._ocr_engine is None:
                    self._ocr_engine = OnnxPpOcrEngine.from_local_dir(
                        self._model_dir, config=self._config)
        return self._ocr_engine
    def get_receipt(self, receipt_id: str, *, run_id: str, tool: str = "receipt_get",
        allowed_ids_override: Iterable[str] | None = None, staged_entry: Any = _UNSET
    ) -> ToolResult:
        rid = receipt_id if isinstance(receipt_id, str) else ""
        try:
            if not _is_valid_receipt_id(receipt_id):
                return _status_res(rid, "error", "invalid_receipt_id")
            eff = (self._allowed_ids if allowed_ids_override is None
                   else frozenset(allowed_ids_override))
            if receipt_id not in eff:
                return _status_res(receipt_id, "error", "receipt_id_not_attached")
            st = self._pop_staged(receipt_id) if staged_entry is _UNSET else staged_entry
            if isinstance(st, ToolResult):
                return st
            raw = st if isinstance(st, bytes) else self.resolve_verified_image_bytes(receipt_id)
            return self._run_ocr_and_verify(
                receipt_id, raw, hashlib.sha256(raw).hexdigest(), run_id=run_id, tool=tool)
        except Exception as exc:
            _, st_err, code = _err_spec(exc)
            return _status_res(rid, st_err, code)
    def _run_ocr_and_verify(self, rid: str, raw: bytes, expected_sha: str, *,
        run_id: str, tool: str) -> ToolResult:
        _decode_and_normalize_image_bytes(raw, self._config)
        if (tr := self._get_engine().recognize_image(raw)).image_sha256 != expected_sha:
            raise _oc.ReceiptOcrIntegrityError("ocr_transcript_sha256_mismatch")
        ext = extract_and_ground_receipt(rid, tr, self._config)
        meta = _oc.ReceiptImageMeta(image_sha256=tr.image_sha256, image_width=tr.image_width,
            image_height=tr.image_height, ocr_fingerprint_id=tr.ocr_fingerprint_id)
        regs = {g.evidence_id: g for k, g in ext.field_regions.items()
                if k == g.field_name or k == g.evidence_id}
        vkw: dict[str, Any] = {"verify_fn": self._verify_fn} if self._verify_fn is not None else {}
        return verify_and_build_receipt_result(rid, ext.receipt_payload, tool=tool, run_id=run_id,
            ocr_text="\n".join(ext.merged_ocr_lines), field_regions=regs, image_meta=meta,
            source_version=f"{RECEIPT_SOURCE_VERSION}:ocr-{tr.ocr_fingerprint_id[:12]}",
            extra_warnings=ext.warnings, redact_issue_messages=True, extra_taint_texts=(
            *ext.raw_ocr_lines, *ext.merged_ocr_lines, *ext.sanitized_taint_signals), **vkw)
    # fmt: on

    def __repr__(self) -> str:
        has_r, has_e = self._images_root is not None, self._ocr_engine is not None
        return f"LocalOcrReceiptBackend(has_root={has_r}, has_engine={has_e})"


# fmt: off
__all__ = ["LocalOcrReceiptBackend", "close_call_stage_scope", "current_call_stage",
    "extract_verified_field_regions", "open_call_stage_scope", "render_masked_evidence_crop",
    "resolve_default_receipt_images_dir", "resolve_receipt_runtime_config"]
