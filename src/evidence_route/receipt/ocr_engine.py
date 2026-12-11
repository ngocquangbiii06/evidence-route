"""Air-gapped PP-OCRv5 + AsterNet ONNX engine and precomputed OCR fixture engine (v3.4)."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import unicodedata
from collections.abc import Callable
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
from pydantic import ValidationError

import evidence_route.receipt.ocr_contracts as c

# fmt: off
_REPO_ROOT, _SHARD_MARKERS = Path(__file__).resolve().parents[3], (b"external_data", b".onnx_data")
_PNG_MAGIC, _JPEG_MAGIC, _UTF8_BOM = b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"\xef\xbb\xbf"
_IE, _UE, _BE = c.ReceiptOcrIntegrityError, c.ReceiptOcrUnavailableError, c.ReceiptImageInputError
_JSON_ERR = (UnicodeDecodeError, ValidationError, ValueError)
_IMG_ERR = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)
_F32 = NDArray[np.float32]
_U8 = NDArray[np.uint8]
_Mask = NDArray[np.bool_]
_Band = tuple[int, int, int, int]
_Ink = tuple[float, float, float, float, _Mask | None]
_Chars = tuple[str, ...]
_Quad = c.QuadPolygon
_QPair = tuple[_F32, _Quad]
_Line = c.OcrLineObservation
_Page = c.OcrPageTranscript
_Fp = c.OcrEngineFingerprint
_Spec = c.PinnedOcrModelSpec
_Cfg = c.ReceiptOcrConfig
_BBOX, _Meta = c.polygon_to_clamped_bbox, c.PrecomputedOcrFixtureMeta
_PAD_Y = np.array([-1.5, -1.5, 1.5, 1.5], dtype=np.float32)
def _req(ok: bool, err: type[c.ReceiptOcrError], code: str) -> None:
    if not ok:
        raise err(code)
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
def _ci(v: float, hi: int) -> int:
    return max(0, min(hi, int(round(v))))
def _try[T](fn: Callable[[], T], exc_t: Any, err: type[c.ReceiptOcrError], code: str) -> T:
    try:
        return fn()
    except c.ReceiptOcrError:
        raise
    except exc_t as exc:
        raise err(code) from exc

def resolve_default_ocr_model_dir() -> Path:
    """Resolve local OCR model directory from env override, checkout, or main git worktree."""
    if env_val := os.environ.get(c.ENV_OCR_MODEL_DIR, "").strip():
        return Path(env_val).expanduser().resolve()
    sub = c.DEFAULT_OCR_MODEL_SUBDIR
    local, git_f = _REPO_ROOT / "models" / sub, _REPO_ROOT / ".git"
    if not local.is_dir() and git_f.is_file():
        try:
            first = git_f.read_text("utf-8").strip().splitlines()[0].strip()
        except (OSError, IndexError):
            first = ""
        if first[:7] == "gitdir:":
            gd = (_REPO_ROOT / first[7:].strip()).resolve()
            if len(gd.parents) >= 3 and (md := gd.parents[2] / "models" / sub).is_dir():
                return md
    return local
def _verify_pinned_ocr_artifacts(mdir: Path, spec: _Spec) -> tuple[Path, Path, _Chars]:
    _req(mdir.is_dir(), _UE, "ocr_model_dir_missing")
    base, fp, out = mdir.resolve(), spec.fingerprint, {}
    for tag in ("det", "rec", "charset"):
        rel, sha = getattr(fp, f"{tag}_relpath"), getattr(fp, f"{tag}_sha256")
        _req(c.is_safe_relpath(rel), _IE, f"ocr_unsafe_relpath:{tag}")
        cur = mdir
        for part in rel.split("/"):
            _req(not (cur := cur / part).is_symlink(), _IE, f"ocr_unsafe_relpath:{tag}")
        _req((res := cur.resolve()).is_relative_to(base), _IE, f"ocr_unsafe_relpath:{tag}")
        _req(res.is_file(), _UE, f"ocr_missing_artifact:{tag}")
        data = _try(res.read_bytes, OSError, _UE, f"ocr_unreadable_artifact:{tag}")
        _req(_sha(data) == sha, _IE, f"ocr_sha256_mismatch:{tag}")
        _req(tag == "charset" or not any(m in data for m in _SHARD_MARKERS),
             _IE, f"ocr_external_shard_disallowed:{tag}")
        out[tag] = (res, data)
    obj = _try(lambda: json.loads(out["charset"][1]), _JSON_ERR, _IE, "ocr_charset_invalid")
    chars = obj.get("chars") if isinstance(obj, dict) else None
    if not (isinstance(chars, list) and len(chars) >= 64 and chars[0] == "<blank>"
            and all(isinstance(x, str) for x in chars)):
        raise _IE("ocr_charset_invalid")
    return out["det"][0], out["rec"][0], tuple(chars)
def _decode_and_normalize_image_bytes(image_bytes: bytes, cfg: _Cfg) -> tuple[_U8, int, int, str]:
    b, mx, mb = image_bytes, cfg.max_image_pixels, cfg.max_image_bytes
    _req(isinstance(b, bytes) and 0 < len(b) <= mb, _BE, "image_bytes_out_of_bounds")
    _req(b[:8] == _PNG_MAGIC or b[:3] == _JPEG_MAGIC, _BE, "image_format_unsupported")
    def _chk(sz: tuple[int, int]) -> None:
        ok = 16 <= sz[0] <= 4096 and 16 <= sz[1] <= 4096 and sz[0] * sz[1] <= mx
        _req(ok, _BE, "image_dimensions_out_of_bounds")
    def _open() -> tuple[_U8, int, int]:
        with Image.open(io.BytesIO(b)) as opened:
            _chk(opened.size)
            img = ImageOps.exif_transpose(opened) or opened
            _chk(img.size)
            return np.ascontiguousarray(np.asarray(img.convert("RGB"), np.uint8)), *img.size
    arr, w, h = _try(_open, _IMG_ERR, _BE, "image_decode_failed")
    return arr, int(w), int(h), _sha(b)
def _order_and_clamp_quad(raw_box: Any, w: int, h: int) -> tuple[_F32, _Quad] | None:
    arr = np.asarray(raw_box, dtype=np.float32)
    if arr.shape != (4, 2) or not bool(np.all(np.isfinite(arr))):
        return None
    bx = sorted((float(p[0]), float(p[1])) for p in arr)
    lt, rt = sorted(bx[:2], key=lambda pt: pt[1]), sorted(bx[2:], key=lambda pt: pt[1])
    quad = np.array([lt[0], rt[0], rt[1], lt[1]], dtype=np.float32)
    pts = [(_ci(float(p[0]), w), _ci(float(p[1]), h)) for p in quad]
    poly: _Quad = (pts[0], pts[1], pts[2], pts[3])
    lb = _BBOX(poly, w, h)
    ok = c.is_valid_non_self_intersecting_quad(poly) and lb[2] - lb[0] >= 4 and lb[3] - lb[1] >= 4
    return (quad, poly) if ok else None
def _warp_and_prep_crop(rgb: _U8, quad: _F32, rec_h: int) -> _F32 | None:
    import cv2
    h_f, w_f, norm = float(rgb.shape[0]), float(rgb.shape[1]), np.linalg.norm
    src = quad.copy()
    src[:, 0], src[:, 1] = np.clip(src[:, 0], 0.0, w_f), np.clip(src[:, 1] + _PAD_Y, 0.0, h_f)
    w_c = int(round(float(max(norm(src[1] - src[0]), norm(src[2] - src[3])))))
    h_c = int(round(float(max(norm(src[3] - src[0]), norm(src[2] - src[1])))))
    if w_c < 4 or h_c < 4:
        return None
    dst = np.array([[0., 0.], [w_c - 1., 0.], [w_c - 1., h_c - 1.], [0., h_c - 1.]], np.float32)
    wp, pt, rs = cv2.warpPerspective, cv2.getPerspectiveTransform, cv2.resize
    strip = wp(rgb, pt(src, dst), (w_c, h_c), borderMode=cv2.BORDER_REPLICATE)
    gray = strip.mean(axis=2, dtype=np.float32)
    med_b = float(np.median(np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))))
    hm, wm = max(1, h_c // 6), max(1, w_c // 6)
    ctr = gray[hm:max(hm + 1, h_c - hm), wm:max(wm + 1, w_c - wm)]
    d_br = float(np.percentile(ctr, 90)) - med_b
    if d_br > (med_b - float(np.percentile(ctr, 10))) and d_br > 20.0:
        strip = (255 - strip).astype(np.uint8)
    rcrop = rs(strip, (max(16, round(w_c * rec_h / h_c)), rec_h), interpolation=cv2.INTER_LINEAR)
    return (rcrop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
def _warp_ink(rgb: _U8, quad: _F32, min_w: int = 4, min_h: int = 6) -> tuple[Any, ...] | None:
    import cv2
    norm = np.linalg.norm
    raw = np.column_stack((np.clip(quad[:, 0], 0.0, rgb.shape[1]),
                           np.clip(quad[:, 1], 0.0, rgb.shape[0]))).astype(np.float32)
    w_r = int(round(float(max(norm(raw[1] - raw[0]), norm(raw[2] - raw[3])))))
    h_r = int(round(float(max(norm(raw[3] - raw[0]), norm(raw[2] - raw[1])))))
    if w_r < min_w or h_r < min_h:
        return None
    dst = np.array([[0., 0.], [w_r, 0.], [w_r, h_r], [0., h_r]], np.float32)
    gray = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(raw, dst), (w_r, h_r),
                               borderMode=cv2.BORDER_REPLICATE).mean(axis=2, dtype=np.float32)
    bdr = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
    bg, mad = float(np.median(bdr)), float(np.median(np.abs(bdr - np.median(bdr))))
    return raw, w_r, h_r, np.abs(gray - bg), min(45.0, max(20.0, 4.0 * mad)), 2 if mad > 3 else 1
def _band_stats(ink: _Mask, dn: _F32, a: int, b: int, mpx: int) -> float | None:
    rc = ink[a:b].sum(axis=1) if b - a >= 10 else np.empty(0, np.intp)
    if (ys := np.flatnonzero(rc >= mpx)).size < 8:
        return None
    y0, y1 = a + int(ys[0]), a + int(ys[-1])
    if y1 - y0 + 1 < 10 or int((dn[y0 : y1 + 1] > 0.015).sum()) < 8:
        return None
    xs = np.flatnonzero(ink[y0 : y1 + 1].sum(axis=0) >= mpx)
    bw, pk = (int(xs[-1] - xs[0] + 1) if xs.size else 0), float(dn[y0 : y1 + 1].max())
    return pk if bw >= 16 and (pk > 0.08 or (pk > 0.04 and float(rc.max()) / bw > 0.25)) else None
def _split_ink_bands(ink: _Mask, dn: _F32, lo: int, hi: int, mpx: int, d: int = 0) -> list[_Band]:
    if (ys := np.flatnonzero(ink[lo:hi].sum(axis=1) >= mpx)).size == 0:
        return []
    y0, y1 = lo + int(ys[0]), lo + int(ys[-1])
    if d < 3 and y1 - y0 + 1 >= 21:
        cands = sorted((v for v in range(y0 + 10, y1 - 9) if float(dn[v]) <= 0.012),
                       key=lambda v: (round(float(dn[v]), 6), abs(v - 0.5 * (y0 + y1))))
        for v in cands:
            pt, pb = _band_stats(ink, dn, lo, v, mpx), _band_stats(ink, dn, v + 1, hi, mpx)
            if pt is not None and pb is not None and float(dn[v]) <= min(0.012, 0.15 * min(pt, pb)):
                return (_split_ink_bands(ink, dn, lo, v, mpx, d + 1)
                        + _split_ink_bands(ink, dn, v + 1, hi, mpx, d + 1))
    xs = np.flatnonzero(ink[y0 : y1 + 1].sum(axis=0) >= mpx)
    return [(y0, y1, int(xs[0]), int(xs[-1]))] if xs.size else []
def _split_merged_quad(rgb: _U8, quad: _F32, poly: _Quad, w: int, h: int) -> list[_QPair]:
    if (wi := _warp_ink(rgb, quad, 16, 40)) is None:
        return [(quad, poly)]
    raw, w_r, h_r, diff, thr0, mpx = wi
    hi_t = max(thr0, 0.30 * float(np.percentile(diff, 98)))
    bands = next((bs for t in ((thr0, hi_t) if hi_t > thr0 + 5.0 else (thr0,)) if len(bs :=
        _split_ink_bands(k := diff > t, k.mean(axis=1, dtype=np.float32), 0, h_r, mpx)) >= 2), [])
    if len(bands) < 2:
        return [(quad, poly)]
    out, (p0, p1, p2, p3) = [], (raw[0], raw[1], raw[2], raw[3])
    for i, (by0, by1, bx0, bx1) in enumerate(bands):
        tl = 0.0 if i == 0 else 0.5 * (bands[i - 1][1] + 1 + by0)
        bl = float(h_r) if i + 1 == len(bands) else 0.5 * (by1 + 1 + bands[i + 1][0])
        v0, v1 = max(tl, by0 - 1.5) / float(h_r), min(bl, by1 + 2.5) / float(h_r)
        u0, u1 = max(0.0, bx0 - 2.0) / float(w_r), min(float(w_r), bx1 + 3.0) / float(w_r)
        pts = [(p0 + (p1 - p0) * u) * (1.0 - v) + (p3 + (p2 - p3) * u) * v
               for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
        if (od := _order_and_clamp_quad(np.array(pts, dtype=np.float32), w, h)) is not None:
            out.append(od)
    return out if len(out) >= 2 else [(quad, poly)]
def _ink_profile(rgb: _U8, quad: _F32) -> _Ink:
    if (wi := _warp_ink(rgb, quad)) is None:
        return 0.0, 1.0, 0.0, 1.0, None
    _, w_r, h_r, diff, thr, mpx = wi
    ink = diff > thr
    if (ys := np.flatnonzero(ink.sum(axis=1) >= mpx)).size == 0 or int(ys[-1] - ys[0] + 1) < 6:
        return 0.0, 1.0, 0.0, 1.0, None
    cols = ink[int(ys[0]) : int(ys[-1]) + 1, :].sum(axis=0) >= mpx
    xs = np.flatnonzero(cols)
    u0, u1 = ((max(0.0, (int(xs[0]) - 0.5) / w_r), min(1.0, (int(xs[-1]) + 1.5) / w_r))
              if xs.size > 0 and int(xs[-1] - xs[0] + 1) >= 4 else (0.0, 1.0))
    return u0, u1, max(0.0, (int(ys[0]) - 0.5) / h_r), min(1.0, (int(ys[-1]) + 1.5) / h_r), cols
def _quad_subbox(q: _F32, u0: float, u1: float, v0: float, v1: float,
                 w: int, h: int, fb: _Quad) -> _Quad:
    p0, p1, p2, p3 = q[0], q[1], q[2], q[3]
    def _pt(u: float, v: float) -> tuple[int, int]:
        r = (p0 + (p1 - p0) * u) * (1.0 - v) + (p3 + (p2 - p3) * u) * v
        return (_ci(float(r[0]), w), _ci(float(r[1]), h))
    poly: _Quad = (_pt(u0, v0), _pt(u1, v0), _pt(u1, v1), _pt(u0, v1))
    wb = _BBOX(poly, w, h)
    if c.is_valid_non_self_intersecting_quad(poly) and wb[0] < wb[2] and wb[1] < wb[3]:
        return poly
    x0, y0, x1, y1 = wb
    x0, x1 = ((x0, x0 + 1) if x0 + 1 <= w else (max(0, x0 - 1), x0)) if x0 == x1 else (x0, x1)
    y0, y1 = ((y0, y0 + 1) if y0 + 1 <= h else (max(0, y0 - 1), y0)) if y0 == y1 else (y0, y1)
    rep: _Quad = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return rep if c.is_valid_non_self_intersecting_quad(rep) else fb
def _word_u_span(t0: int, t1: int, pt1: int | None, nt0: int | None,
                 tot: int, cols: NDArray[np.bool_] | None) -> tuple[float, float]:
    lo = (pt1 + t0 + 1.0) / (2.0 * tot) if pt1 is not None and t0 > pt1 else 0.0
    hi = (t1 + nt0 + 1.0) / (2.0 * tot) if nt0 is not None and nt0 > t1 else 1.0
    u0, u1 = max(lo, (t0 - 0.6) / float(tot)), min(hi, (t1 + 1.6) / float(tot))
    if cols is not None and u1 > u0:
        c0 = 0 if pt1 is None else max(0, int(u0 * len(cols)))
        c1 = len(cols) if nt0 is None else min(len(cols), int(u1 * len(cols) + 0.9999))
        if c1 > c0 and (xs := np.flatnonzero(cols[c0:c1])).size > 0:
            u0 = max(lo, (c0 + int(xs[0]) - 0.5) / len(cols))
            u1 = min(hi, (c0 + int(xs[-1]) + 1.5) / len(cols))
    return (u0, u1) if u1 > u0 else (max(lo, t0 / float(tot)), min(hi, (t1 + 1.0) / float(tot)))
def _decode_ctc_line(logits: _F32, cs: _Chars, quad: _F32, poly: _Quad,
                     w: int, h: int, ink: _Ink) -> _Line | None:
    lp = logits[:, 0, :] if logits.ndim == 3 else logits
    if lp.ndim != 2 or lp.shape[0] == 0 or lp.shape[1] != len(cs):
        return None
    exp_s = np.exp(lp - lp.max(axis=-1, keepdims=True))
    p, ix = exp_s / exp_s.sum(axis=-1, keepdims=True), [int(i) for i in lp.argmax(-1).tolist()]
    em = [(cs[i], t, float(p[t, i])) for t, i in enumerate(ix) if i and (not t or i != ix[t - 1])]
    s0 = next((k for k, x in enumerate(em) if not x[0].isspace()), len(em))
    s1 = next((k + 1 for k in range(len(em) - 1, -1, -1) if not em[k][0].isspace()), 0)
    em, nfc = em[s0:s1], unicodedata.normalize
    txt = nfc("NFC", "".join(x[0] for x in em))
    if not em or not txt.strip():
        return None
    lu0, lu1, v0, v1, cols = ink
    poly = _quad_subbox(quad, lu0, lu1, v0, v1, w, h, poly) if cols is not None else poly
    runs = [list(grp) for is_ws, grp in groupby(em, key=lambda x: x[0].isspace()) if not is_ws]
    words, tot = [], int(lp.shape[0])
    for i, run in enumerate(runs):
        wu0, wu1 = ((lu0, lu1) if len(runs) == 1 and cols is not None else _word_u_span(
            run[0][1], run[-1][1], runs[i - 1][-1][1] if i else None,
            runs[i + 1][0][1] if i + 1 < len(runs) else None, tot, cols))
        wp = _quad_subbox(quad, wu0, wu1, v0, v1, w, h, poly)
        wc = min(1.0, max(0.0, round(sum(x[2] for x in run) / len(run), 6)))
        wt = nfc("NFC", "".join(x[0] for x in run))
        words.append(c.OcrWordBox(text=wt, bbox=_BBOX(wp, w, h), polygon=wp, confidence=wc))
    lc = min(1.0, max(0.0, round(sum(x[2] for x in em) / len(em), 6)))
    return _Line(text=txt, bbox=_BBOX(poly, w, h), polygon=poly, confidence=lc, words=tuple(words))
def _init_runtimes(
    det_p: Path, rec_p: Path, fp: _Fp, threads: int,
    det_f: Callable[..., Any] | None, rec_f: Callable[..., Any] | None,
) -> tuple[Any, Any, str]:
    ep, t = "EngineConfig.onnxruntime", max(1, int(threads))
    params: dict[str, Any] = {
        "Global.use_det": True, "Global.use_cls": False, "Global.use_rec": False,
        "Global.log_level": "CRITICAL", "Det.model_path": str(det_p),
        "Det.limit_side_len": fp.det_limit_side_len, "Det.limit_type": fp.det_limit_type,
        f"{ep}.use_cuda": False, f"{ep}.intra_op_num_threads": t, f"{ep}.inter_op_num_threads": 1}
    if det_f is None:
        from rapidocr import EngineType, RapidOCR
        for name in ("RapidOCR", "rapidocr"):
            lg = logging.getLogger(name)
            lg.setLevel(logging.CRITICAL)
            lg.propagate, lg.handlers[:] = False, [logging.NullHandler()]
        det = RapidOCR(params={**params, "Det.engine_type": EngineType.ONNXRUNTIME})
    else:
        det = det_f(params={**params, "Det.engine_type": "onnxruntime"})
    if rec_f is None:
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads, so.log_severity_level = t, 1, 3
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        rec = ort.InferenceSession(str(rec_p), sess_options=so, providers=["CPUExecutionProvider"])
    else:
        rec = rec_f(str(rec_p), providers=["CPUExecutionProvider"])
    rec_in = str(rec.get_inputs()[0].name)
    det(np.full((32, 64, 3), 255, np.uint8))
    rec.run(None, {rec_in: np.ones((1, 3, fp.rec_input_height, 32), np.float32)})
    return det, rec, rec_in
class OnnxPpOcrEngine:
    """Air-gapped local OCR engine pairing PP-OCRv5 detector with AsterNet Vietnamese recognizer."""
    def __init__(self, spec: _Spec, cfg: _Cfg, rt: tuple[Any, Any, str], cs: _Chars) -> None:
        self._spec, self._cfg, (self._det, self._rec, self._rec_in), self._chars = spec, cfg, rt, cs
    @classmethod
    def from_local_dir(
        cls, model_dir: Path | None = None, *, spec: _Spec = c.DEFAULT_PINNED_PPOCR_V5_MODEL,
        config: _Cfg | None = None, intra_op_threads: int = 1,
        _det_factory: Callable[..., Any] | None = None,
        _rec_session_factory: Callable[..., Any] | None = None,
    ) -> OnnxPpOcrEngine:
        resolved = resolve_default_ocr_model_dir() if model_dir is None else Path(model_dir)
        det_p, rec_p, chars = _verify_pinned_ocr_artifacts(resolved, spec)
        rt = _try(lambda: _init_runtimes(det_p, rec_p, spec.fingerprint, intra_op_threads,
                  _det_factory, _rec_session_factory), Exception, _UE, "ocr_engine_init_failed")
        return cls(spec, config or c.ReceiptOcrConfig(), rt, chars)
    @property
    def fingerprint(self) -> _Fp:
        return self._spec.fingerprint
    def recognize_image(self, image_bytes: bytes, *, receipt_id: str | None = None) -> _Page:
        rgb, w, h, sha256 = _decode_and_normalize_image_bytes(image_bytes, self._cfg)
        det_out = self._det(np.ascontiguousarray(rgb[:, :, ::-1]))
        raw_boxes = det_out.boxes if hasattr(det_out, "boxes") else det_out
        lines, rec_h = [], self._spec.fingerprint.rec_input_height
        for box in () if raw_boxes is None else raw_boxes:
            if (od := _order_and_clamp_quad(box, w, h)) is None:
                continue
            for sq, sp in _split_merged_quad(rgb, od[0], od[1], w, h):
                if (ten := _warp_and_prep_crop(rgb, sq, rec_h)) is not None:
                    logits = np.asarray(self._rec.run(None, {self._rec_in: ten})[0], np.float32)
                    prof = _ink_profile(rgb, sq)
                    if (obs := _decode_ctc_line(logits, self._chars, sq, sp, w, h, prof)):
                        lines.append(obs)
        lines.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))
        return _Page(image_sha256=sha256, image_width=w, image_height=h,
                     ocr_fingerprint_id=self._spec.fingerprint.fingerprint_id, lines=tuple(lines))
    def __repr__(self) -> str:
        return f"OnnxPpOcrEngine(fp={self._spec.fingerprint.fingerprint_id[:12]!r}, redacted=True)"
    __str__ = __repr__
class PrecomputedOcrEngine:
    """Offline OCR engine backed by SHA-256 verified precomputed OcrPageTranscript JSONL."""
    def __init__(self, fp: _Fp, by_sha256: dict[str, _Page], cfg: _Cfg) -> None:
        self._fp, self._by_sha256, self._cfg = fp, by_sha256, cfg
    @classmethod
    def from_files(
        cls, jsonl_path: Path, meta_path: Path, *,
        expected_fingerprint: _Fp | None = None, config: _Cfg | None = None,
    ) -> PrecomputedOcrEngine:
        _req(jsonl_path.is_file() and meta_path.is_file(), _UE, "precomputed_file_missing")
        m_raw, j_raw = _try(lambda: (meta_path.read_bytes(), jsonl_path.read_bytes()),
                            OSError, _UE, "precomputed_read_failed")
        _req(m_raw[:3] != _UTF8_BOM and j_raw[:3] != _UTF8_BOM, _IE, "precomputed_bom")
        meta = _try(lambda: _Meta.model_validate_json(m_raw), _JSON_ERR, _IE, "precomputed_meta")
        _req(expected_fingerprint in (None, meta.fingerprint), _IE, "precomputed_fp_mismatch")
        _req(_sha(j_raw) == meta.transcripts_jsonl_sha256, _IE, "precomputed_jsonl_sha256")
        tlines = _try(lambda: j_raw.decode().splitlines(), _JSON_ERR, _IE, "precomputed_utf8")
        index, fp_id, val_p = {}, meta.fingerprint.fingerprint_id, _Page.model_validate_json
        for line in tlines:
            _req(bool(line.strip()), _IE, "precomputed_jsonl_empty_line")
            tr = _try(lambda ln=line: val_p(ln), _JSON_ERR, _IE, "precomputed_row")
            _req(tr.ocr_fingerprint_id == fp_id, _IE, "precomputed_row_fp_mismatch")
            _req(tr.image_sha256 not in index, _IE, "precomputed_duplicate_sha256")
            index[tr.image_sha256] = tr
        _req(len(index) == meta.image_count, _IE, "precomputed_count_mismatch")
        h_sha = _sha("\n".join(sorted(index)).encode())
        _req(h_sha == meta.image_hashes_sha256, _IE, "precomputed_hashes")
        return cls(meta.fingerprint, index, config or c.ReceiptOcrConfig())
    @property
    def fingerprint(self) -> _Fp:
        return self._fp
    def recognize_image(self, image_bytes: bytes, *, receipt_id: str | None = None) -> _Page:
        _, _, _, sha256 = _decode_and_normalize_image_bytes(image_bytes, self._cfg)
        if (tr := self._by_sha256.get(sha256)) is None:
            raise _UE("precomputed_ocr_image_miss")
        return tr
    def __repr__(self) -> str:
        fp_s, n = self._fp.fingerprint_id[:12], len(self._by_sha256)
        return f"PrecomputedOcrEngine(fp={fp_s!r}, images={n}, redacted=True)"
    __str__ = __repr__
# fmt: on

__all__ = ["OnnxPpOcrEngine", "PrecomputedOcrEngine", "resolve_default_ocr_model_dir"]
