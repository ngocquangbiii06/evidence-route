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

import cv2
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
_BBOX, _Meta, _PINT = c.polygon_to_clamped_bbox, c.PrecomputedOcrFixtureMeta, c.polygons_intersect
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
    if env_val := os.environ.get(c.ENV_OCR_MODEL_DIR, "").strip():
        return Path(env_val).expanduser().resolve()
    local, git_f = _REPO_ROOT / "models" / (sub := c.DEFAULT_OCR_MODEL_SUBDIR), _REPO_ROOT / ".git"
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
    base, fp, out = mdir.resolve(), spec.fingerprint, {}
    for tag in ("det", "rec", "charset"):
        cur, rel, sha = mdir, getattr(fp, f"{tag}_relpath"), getattr(fp, f"{tag}_sha256")
        _req(c.is_safe_relpath(rel), _IE, f"ocr_unsafe_relpath:{tag}")
        for part in rel.split("/"):
            _req(not (cur := cur / part).is_symlink(), _IE, f"ocr_unsafe_relpath:{tag}")
        _req((res := cur.resolve()).is_relative_to(base), _IE, f"ocr_unsafe_relpath:{tag}")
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
    def _open() -> tuple[_U8, int, int]:
        with Image.open(io.BytesIO(b)) as opened:
            _req(16 <= min(s := opened.size) and max(s) <= 4096 and s[0] * s[1] <= mx, _BE, "dims")
            img = ImageOps.exif_transpose(opened) or opened
            return np.ascontiguousarray(np.asarray(img.convert("RGB"), np.uint8)), *img.size
    return (*_try(_open, _IMG_ERR, _BE, "image_decode_failed"), _sha(b))
def _order_and_clamp_quad(raw_box: Any, w: int, h: int) -> tuple[_F32, _Quad] | None:
    if (arr := np.asarray(raw_box, np.float32)).shape != (4, 2) or not bool(np.isfinite(arr).all()):
        return None
    bx = sorted((float(p[0]), float(p[1])) for p in arr)
    lt, rt = sorted(bx[:2], key=lambda pt: pt[1]), sorted(bx[2:], key=lambda pt: pt[1])
    quad = np.array([lt[0], rt[0], rt[1], lt[1]], dtype=np.float32)
    pts = [(_ci(float(p[0]), w), _ci(float(p[1]), h)) for p in quad]
    lb = _BBOX(poly := (pts[0], pts[1], pts[2], pts[3]), w, h)
    ok = c.is_valid_non_self_intersecting_quad(poly) and lb[2] - lb[0] >= 4 and lb[3] - lb[1] >= 4
    return (quad, poly) if ok else None
def _bilerp_quad(q: _F32, u0: float, u1: float, v0: float, v1: float) -> _F32:
    return np.array([(q[0] + (q[1] - q[0]) * u) * (1. - v) + (q[3] + (q[2] - q[3]) * u) * v
                     for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))], dtype=np.float32)
def _warp_quad(rgb: _U8, quad: _F32, pad: float = 0.0, mw: int = 4,
               mh: int = 4) -> tuple[_F32, _U8, _F32, float, float, Any] | None:
    src, nrm = quad.copy(), np.linalg.norm
    src[:, 0] = np.clip(src[:, 0], 0.0, float(rgb.shape[1]))
    src[:, 1] = np.clip(src[:, 1] + np.array([-pad, -pad, pad, pad], np.float32), 0., rgb.shape[0])
    wc = int(round(float(max(nrm(src[1] - src[0]), nrm(src[2] - src[3])))))
    hc = int(round(float(max(nrm(src[3] - src[0]), nrm(src[2] - src[1])))))
    if wc < mw or hc < mh:
        return None
    dst = np.array([[0., 0.], [wc - 1., 0.], [wc - 1., hc - 1.], [0., hc - 1.]], np.float32)
    hm, rep = cv2.getPerspectiveTransform(src, dst), cv2.BORDER_REPLICATE
    st = np.asarray(cv2.warpPerspective(rgb, hm, (wc, hc), borderMode=rep), np.uint8)
    g = st.mean(axis=2, dtype=np.float32)
    return src, st, g, (bg := float(np.median(g))), float(np.median(np.abs(g - bg))), hm
def _trim_rows(rc: Any, hc: int, wc: int, mpx: int, top: bool, bot: bool) -> tuple[int, int, bool]:
    mid, vl = hc // 2, max(1, int(0.02 * wc))
    lo = (next((v + 1 for v in range(min(hc - 5, max(2, mid + 2)), 0, -1) if int(rc[v]) <= vl
                and (rc[:v] > vl).any() and int((rc[v + 1 :] >= mpx).sum()) >= 6), 0)
          if top and (rc[: min(5, mid)] >= mpx).any() else 0)
    hi = (next((v - 1 for v in range(max(4, mid - 2), hc - 1) if int(rc[v]) <= vl
                and (rc[v + 1 :] > vl).any() and int((rc[lo:v] >= mpx).sum()) >= 6), hc - 1)
          if bot and (rc[max(mid + 1, hc - 5) :] >= mpx).any() else hc - 1)
    return lo, hi, lo > 0 or hi < hc - 1
def _warp_and_prep_crop(rgb: _U8, quad: _F32, top_ov: bool = False, bot_ov: bool = False,
        pbg: bool = False, thi: bool = False) -> tuple[_U8, _Mask, _Ink | None] | None:
    if (wq := _warp_quad(rgb, quad, 1.5)) is None:
        return None
    src, st, g, bg, mad, _ = wq
    (hc, wc), hm, wm = st.shape[:2], max(1, st.shape[0] // 6), max(1, st.shape[1] // 6)
    ctr = g[hm : max(hm + 1, hc - hm), wm : max(wm + 1, wc - wm)]
    if float(np.percentile(ctr, 90)) - bg > max(20.0, bg - float(np.percentile(ctr, 10))):
        st, g, bg = (255 - st).astype(np.uint8), 255.0 - g, 255.0 - bg
    p99, mpx = float(np.percentile(diff := np.abs(g - bg), 99.5)), 1 + int(mad > 3.0)
    work, ink = st, diff > min(40.0, max(12.0, 3.5 * mad, 0.22 * p99))
    lo, hi, tr = _trim_rows(rc := ink.sum(axis=1), hc, wc, mpx, top_ov, bot_ov)
    if thi and not tr and p99 > 60. and mad < 5. and (t2 := _trim_rows(
            r2 := (i2 := diff > max(40, .35 * p99)).sum(1), hc, wc, mpx, top_ov, bot_ov))[2]:
        ink, rc, (lo, hi, tr) = i2, r2, t2
    ys, t_ink = np.flatnonzero(rc[lo : hi + 1] >= mpx), None
    if ys.size >= 4:
        iy0, iy1, ih = lo + int(ys[0]), lo + int(ys[-1]), int(ys[-1] - ys[0]) + 1
        if tr:
            p99 = float(np.percentile(diff[iy0 : iy1 + 1], 99.5))
            cols, tp = ink[iy0 : iy1 + 1].sum(axis=0) >= mpx, float(quad[0, 1] - src[0, 1])
            xs, qh = np.flatnonzero(cols), max(1.0, hc - tp - float(src[3, 1] - quad[3, 1]))
            u0, u1 = ((max(0., (int(xs[0]) - .5) / wc), min(1., (int(xs[-1]) + 1.5) / wc))
                      if xs.size else (0.0, 1.0))
            t_ink = (u0, u1, max(0., (iy0 - .5 - tp) / qh), min(1., (iy1 + 1.5 - tp) / qh), cols)
        if ih >= 5 and (tr or pbg or (ih < 0.62 * hc and wc >= 14 * ih)):
            pv, bv = max(2, round(0.30 * ih)), int(round(max(0.0, min(255.0, bg))))
            work = np.pad(st[iy0 : iy1 + 1], ((pv, pv), (0, 0), (0, 0)), constant_values=bv)
            ink = np.pad(ink[iy0 : iy1 + 1], ((pv, pv), (0, 0)))
    if 14.0 < p99 < 145.0 and mad < 5.0:
        lv = float(np.percentile(work, 0.5))
        work = np.clip((work - lv) * (255.0 / max(20.0, bg - lv)), 0, 255).astype(np.uint8)
    return work, ink, t_ink
def _deskew_frame(rgb: _U8, df: _F32, bg: float, thr: float, hm0: Any, cv: Any) -> Any:
    core, (h, w) = (df > thr).astype(np.float32), df.shape
    def _rot(im: Any, d: float, f: int = 1) -> tuple[Any, Any, int, int]:
        m = cv.getRotationMatrix2D((w * .5, h * .5), d, 1.)
        rw, rh = (int(np.ceil(a * abs(m[0, 0]) + b * abs(m[0, 1]))) for a, b in ((w, h), (h, w)))
        m[:, 2] += [(rw - w) * .5, (rh - h) * .5]
        return (cv.warpAffine(im, m, (rw, rh), flags=f) if d else im), m, rw, rh
    def _sc(d: float) -> float:
        return float((np.diff(_rot(core, d)[0].sum(1)) ** 2).sum())
    bd = max(range(-8, 9), key=lambda d: _sc(float(d))) if float(core.sum()) >= 24. else 0
    deg, bs = max(((bd + s, _sc(bd + s)) for s in (-.5, -.25, 0., .25, .5)), key=lambda x: x[1])
    if float(core.sum()) < 24. or not deg or bs <= 1.08 * _sc(0.):
        return None
    qm, m, rw, rh = _rot(np.ones((h, w), np.uint8), deg, cv.INTER_NEAREST)
    hr, sr = (h_ := np.r_[m, [[0., 0., 1.]]] @ hm0), cv.warpPerspective(
        rgb, h_, (rw, rh), borderMode=cv.BORDER_REPLICATE)
    return np.where(qm > 0, np.abs(sr.mean(2, dtype=np.float32) - bg), np.float32(0.)), rw, rh, hr
def _xspan(k: _Mask, y0: int, y1: int, mp: int, e: int = 0) -> tuple[int, int, Any] | None:
    xa, xb = y0 + int(y1 - y0 >= 9 and e < 0), y1 + 1 - int(y1 - y0 >= 9 and e > 0) * 2
    if not (xs := np.flatnonzero((c := k[xa:xb].sum(0)) >= max(mp, 1 + int(xb - xa > 11)))).size:
        xs = np.flatnonzero((c := k[y0 : y1 + 1].sum(0)) >= mp)
    return (int(xs[0]), int(xs[-1]), c) if xs.size else None
def _band_stats(k: _Mask, a: int, b: int, mp: int, e: int = 0) -> tuple[int, ...] | None:
    if (b - a < 7 or (ys := np.flatnonzero(k[a:b].sum(1) >= mp)).size < 6
            or (bh := (y1 := a + int(ys[-1])) - (y0 := a + int(ys[0])) + 1) < 7
            or not (sp := _xspan(k, y0, y1, mp, e))):
        return None
    src, tr = (s := k[y0 : y1 + 1, sp[0] : sp[1] + 1]).sum(1), (s[:, 1:] != s[:, :-1]).sum(1)
    return ((y0, y1, sp[0], sp[1], mx) if (bw := sp[1] - sp[0] + 1) >= 16 and int(tr.max()) * bh
            >= 1.45 * bw and float((sp[2][sp[0] : sp[1] + 1] >= mp).mean()) >= .3
            and (mx := int(src.max())) >= .2 * bw and int((tr >= 4).sum()) >= 5
            and int((src >= max(mp, int(.06 * bw), int(.3 * mx))).sum()) >= 5 else None)
def _split_ok(k: _Mask, v: int, st: tuple[int, ...], sb: tuple[int, ...], dk: bool = True) -> bool:
    a, b = (st, sb) if st[1] - st[0] < sb[1] - sb[0] else (sb, st)
    if (sh := a[1] - a[0] + 1) < 10 and sh < .28 * (b[1] - b[0] + 1) and a[3] - a[2] + 1 < 4 * sh:
        return False
    x0, x1 = max(st[2], sb[2]), min(st[3], sb[3])
    return (int(k[v].sum()) <= int(.15 * min(st[4], sb[4])) if not dk else
            int((row := k[v] & k[v + 1]).sum()) <= .22 * min(st[4], sb[4])
            or (16 <= x1 - x0 + 1 < .85 * (max(st[3] - st[2], sb[3] - sb[2]) + 1) and (mn := min(
                int(k[u[0] : u[1] + 1, x0 : x1 + 1].sum(1).max()) for u in (st, sb))) >= 6
                and int(row[x0 : x1 + 1].sum()) <= .25 * mn))
def _split_v(k: _Mask, lo: int, hi: int, mp: int, d: int = 0, e: int = 0, dk: bool = True) -> Any:
    if not (ys := np.flatnonzero(k[lo:hi].sum(1) >= mp)).size:
        return []
    y0, y1 = lo + int(ys[0]), lo + int(ys[-1])
    if d < 4 and y1 - y0 >= 14:
        sm, sv = (k[:-1] & k[1:]).sum(1) if dk else k.sum(1), _split_v
        lim = .28 * max(1, int(k[y0:y1+1].sum(1).max())) if dk else max(mp, k.shape[1] * 3 // 100)
        for v in sorted((v for v in range(y0 + 7 - dk, y1 - 6) if sm[v] <= lim),
                        key=lambda v: (int(sm[v]), abs(v - .5 * (y0 + y1)))):
            st, sb = _band_stats(k, lo, v + dk, mp, dk), _band_stats(k, v + 1, hi, mp, -dk)
            if st and sb and _split_ok(k, v, st, sb, dk):
                return sv(k, lo, v + dk, mp, d + 1, dk, dk) + sv(k, v + 1, hi, mp, d + 1, -dk, dk)
    return [(y0, y1, sp[0], sp[1])] if (sp := _xspan(k, y0, y1, mp, e)) else []
def _split_horiz_band(ink: _Mask, band: _Band, mpx: int) -> list[_Band]:
    (y0, y1, x0, _), on = band, ink[band[0] : band[1] + 1, band[2] : band[3] + 1].sum(0) >= mpx
    gmin, pad = max(32, round(2.6 * (y1 - y0 + 1)), round(.15 * ink.shape[1])), np.r_[0, ~on, 0]
    cuts = [(int(s), int(e)) for s, e in np.flatnonzero(pad[1:] != pad[:-1]).reshape(-1, 2)
            if 0 < s and e < len(on) and e - s >= gmin]
    edges, out = ([0, *(k for s, e in cuts for k in (s - 1, e)), len(on) - 1] if cuts else []), []
    for sx0, sx1 in zip(edges[::2], edges[1::2], strict=True):
        sys = np.flatnonzero(ink[y0 : y1 + 1, x0 + sx0 : x0 + sx1 + 1].sum(axis=1) >= mpx)
        if sx1 - sx0 < 7 or not sys.size or int(sys[-1] - sys[0]) < 5:
            return [band]
        out.append((y0 + int(sys[0]), y0 + int(sys[-1]), x0 + sx0, x0 + sx1))
    return out or [band]
def _collect_split_bands(hr: int, df: _F32, t0: float, mp: int, dk: bool = True) -> Any:
    p, fs = float(np.percentile(df, 99.5 if dk else 98.)), (.22, .35, .48, .56)[: 2 + 2 * dk]
    for t in dict.fromkeys((t0, *(max(t0, f * p) for f in fs))):
        hv, out = len(vb := _split_v(k := df > t, 0, hr, mp, dk=dk)) >= 2, []
        for h in [x for b in vb for x in _split_horiz_band(k, b, mp)]:
            hv |= len(sv := _split_v(k[:, h[2] : h[3] + 1], h[0], h[1] + 1, mp, dk=dk)) > 1
            out += [(a, d, h[2] + e, h[2] + f) for a, d, e, f in sv] if len(sv) > 1 else [h]
        if len(out) >= 2 and (hv or not dk):
            return out, dk and t > max(t0, .22 * p)
    return [], False
def _bands_to_quads(bs: list[_Band], ht: bool, fr: Any, w: int, h: int) -> list[_QPair]:
    hi, (fw, fh, _), pt, out = np.linalg.inv(fr[2]), fr, cv2.perspectiveTransform, []
    for y0, y1, x0, x1 in bs:
        ov = [o for o in bs if min(x1, o[3]) + 6 + 3 * ht > max(x0, o[2])]
        tl = max((.5 * (o[1] + 1 + y0) + .5 for o in ov if o[1] < y0), default=0.)
        bl = min((.5 * (y1 + 1 + o[0]) - .5 for o in ov if o[0] > y1), default=float(fh))
        a0, a1 = max(0., x0 - 2. - 2 * ht), min(fw - 1., x1 + 3. + ht)
        b0, b1 = max(tl, y0 - 1.5 - ht), min(bl, y1 + 2.5 + int(ht and y1 - y0 <= 12))
        pts = np.array([[[a0, b0], [a1, b0], [a1, b1], [a0, b1]]], np.float32)
        if b1 > b0 and a1 > a0 and (od := _order_and_clamp_quad(pt(pts, hi)[0], w, h)):
            out.append(od)
    return [] if len(out) < len(bs) or any(_PINT(out[i][1], out[j][1])
        for i in range(len(out)) for j in range(i + 1, len(out))) else out
def _split_merged_quad(rgb: _U8, q: _F32, p: _Quad, w: int, h: int, fb: Any = None) -> list[_QPair]:
    if not (wq := _warp_quad(rgb, q, 0., 16, 20)):
        return [(q, p)]
    (hr, wr), df, mp = wq[1].shape[:2], np.abs(wq[2] - wq[3]), 1 + int(wq[4] > 3)
    t0, fr0 = min(45., max(20., 4. * wq[4])), (wr, hr, wq[5])
    for is_dk in (False, True):
        dk = (_deskew_frame(rgb, df, wq[3], max(t0, .35 * float(np.percentile(df, 99.5))),
                            wq[5], cv2) if is_dk else None)
        for da, *fr in ([dk, (df, *fr0)] if dk else [(df, *fr0)]):
            bs, ht = _collect_split_bands(fr[1], da, t0, mp, is_dk)
            if len(bs) >= 2 and len(out := _bands_to_quads(bs, ht, fr, w, h)) >= 2:
                return out if fb is None else (fb.append(is_dk) or out)
    return [(q, p)]
def _detect_faint_boxes(det: Any, rgb: _U8, qpairs: list[_QPair], w: int, h: int) -> list[_QPair]:
    g = rgb.mean(axis=2, dtype=np.float32)
    d = np.maximum(0.0, cv2.morphologyEx(g, cv2.MORPH_CLOSE,
                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) - g)
    if (mad := float(np.median(np.abs(d - float(np.median(d)))))) > 4.0:
        return []
    fthr, dk = max(14., 5. * mad), cv2.dilate((d >= 120).astype("u1"), np.ones((3, 3), "u1")) > 0
    faint, pbbs = np.where((~dk) & (d > fthr), d, 0.0), [_BBOX(sp, w, h) for _, sp in qpairs]
    uncov = faint.copy()
    for x0, y0, x1, y1 in pbbs:
        uncov[y0:y1, x0:x1] = 0.0
    if int(((uncov > fthr).sum(axis=1) >= 12).sum()) < 5:
        return []
    enh = np.clip(255.0 - 4.5 * np.maximum(0.0, faint - 0.4 * fthr), 0., 255.).astype(np.uint8)
    rboxes = getattr(res := det(np.ascontiguousarray(np.dstack((enh, enh, enh)))), "boxes", res)
    def _cov(b: _Band) -> bool:
        a = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return any((ix := max(0, min(b[2], p[2]) - max(b[0], p[0]))
                    * max(0, min(b[3], p[3]) - max(b[1], p[1]))) > 0.8 * a
                   or ix > 0.45 * (a + (p[2] - p[0]) * (p[3] - p[1]) - ix) for p in pbbs)
    return [od for box in (() if rboxes is None else rboxes)
            if (od := _order_and_clamp_quad(box, w, h)) and not _cov(_BBOX(od[1], w, h))]
def _segment_strip_xs(col_cnt: Any, ww: int, wh: int, rec_h: int) -> list[tuple[int, int]]:
    tw, mw, segs, cur = max(64, round(360 * wh / rec_h)), max(80, round(540 * wh / rec_h)), [], 0
    while ww - cur > mw:
        slo, shi = cur + int(0.55 * tw), min(ww - 4, cur + mw)
        zs = np.flatnonzero(col_cnt[slo:shi] == 0)
        b = (max(np.split(zs, np.flatnonzero(np.diff(zs) > 1) + 1),
                 key=lambda r: (len(r), -abs(slo + int(r[len(r) // 2]) - cur - tw)))
             if zs.size else None)
        sx = slo + (int(b[len(b) // 2]) if b is not None else int(np.argmin(col_cnt[slo:shi])))
        segs.append((cur, cur := sx))
    return [*segs, (cur, ww)] if cur < ww else segs
def _ink_profile(rgb: _U8, quad: _F32) -> _Ink:
    if (wq := _warp_quad(rgb, quad, 0., 4, 6)) is None:
        return 0.0, 1.0, 0.0, 1.0, None
    (h_r, w_r), mpx = wq[1].shape[:2], 1 + int(wq[4] > 3)
    ink = np.abs(wq[2] - wq[3]) > min(45., max(20., 4. * wq[4]))
    if (ys := np.flatnonzero(ink.sum(axis=1) >= mpx)).size == 0 or int(ys[-1] - ys[0] + 1) < 6:
        return 0.0, 1.0, 0.0, 1.0, None
    xs = np.flatnonzero(cols := ink[int(ys[0]) : int(ys[-1]) + 1].sum(0) >= mpx)
    u0, u1 = ((max(0.0, (int(xs[0]) - 0.5) / w_r), min(1.0, (int(xs[-1]) + 1.5) / w_r))
              if xs.size > 0 and int(xs[-1] - xs[0] + 1) >= 4 else (0.0, 1.0))
    return u0, u1, max(0.0, (int(ys[0]) - 0.5) / h_r), min(1.0, (int(ys[-1]) + 1.5) / h_r), cols
def _quad_subbox(q: _F32, u0: float, u1: float, v0: float, v1: float,
                 w: int, h: int, fb: _Quad) -> _Quad:
    pts = [(_ci(float(p[0]), w), _ci(float(p[1]), h)) for p in _bilerp_quad(q, u0, u1, v0, v1)]
    wb = _BBOX(poly := (pts[0], pts[1], pts[2], pts[3]), w, h)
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
    if not em or not (txt := nfc("NFC", "".join(x[0] for x in em))).strip():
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
def _init_runtimes(det_p: Path, rec_p: Path, fp: _Fp, threads: int,
                   det_f: Any, rec_f: Any) -> tuple[Any, Any, str]:
    ep, t = "EngineConfig.onnxruntime", max(1, int(threads))
    params: dict[str, Any] = {
        "Global.use_det": True, "Global.use_cls": False, "Global.use_rec": False,
        "Global.log_level": "CRITICAL", "Det.model_path": str(det_p), "Det.score_mode": "slow",
        "Det.limit_side_len": fp.det_limit_side_len, "Det.limit_type": fp.det_limit_type,
        f"{ep}.use_cuda": False, f"{ep}.intra_op_num_threads": t, f"{ep}.inter_op_num_threads": 1}
    if det_f is None:
        from rapidocr import EngineType, RapidOCR
        for name in ("RapidOCR", "rapidocr"):
            (lg := logging.getLogger(name)).setLevel(logging.CRITICAL)
            lg.propagate, lg.handlers[:] = False, [logging.NullHandler()]
        det = RapidOCR(params={**params, "Det.engine_type": EngineType.ONNXRUNTIME})
    else:
        det = det_f(params={**params, "Det.engine_type": "onnxruntime"})
    if rec_f is None:
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        (so := ort.SessionOptions()).execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.intra_op_num_threads, so.inter_op_num_threads, so.log_severity_level = t, 1, 3
        rec = ort.InferenceSession(str(rec_p), sess_options=so, providers=["CPUExecutionProvider"])
    else:
        rec = rec_f(str(rec_p), providers=["CPUExecutionProvider"])
    rec_in = str(rec.get_inputs()[0].name)
    det(np.full((32, 64, 3), 255, np.uint8))
    rec.run(None, {rec_in: np.ones((1, 3, fp.rec_input_height, 32), np.float32)})
    return det, rec, rec_in
def _ov(bb: _Band, bs: list[_Band], skip: int = -1, gap: int = -2) -> tuple[bool, bool]:
    d = [b[1] + b[3] - bb[1] - bb[3] for j, b in enumerate(bs) if j != skip and min(bb[2], b[2])
         > max(bb[0], b[0]) + 2 and min(bb[3], b[3]) - max(bb[1], b[1]) > gap]
    return any(x < -6 for x in d), any(x > 6 for x in d)
def _fb_ok(ss: list[_Line], n: int, oq: _Quad, ps: list[_Line]) -> bool:
    return (len(ss) >= max(2, n) and all(x.confidence >= .75 and x.words and all(u.confidence >= .7
        for u in x.words) for x in ss) and not any(_PINT(a.polygon, b.polygon) for a in ss for b in
        ss if a is not b) and not any(p.confidence >= .75 and _PINT(s.polygon, p.polygon) and (not
        _PINT(oq, p.polygon) or c.compute_bbox_iou(s.bbox, p.bbox) > .25) for s in ss for p in ps))
class OnnxPpOcrEngine:
    def __init__(self, spec: _Spec, cfg: _Cfg, rt: tuple[Any, Any, str], cs: _Chars) -> None:
        self._spec, self._cfg, (self._det, self._rec, self._rec_in), self._chars = spec, cfg, rt, cs
    @classmethod
    def from_local_dir(cls, model_dir: Path | None = None, *, intra_op_threads: int = 1,
        spec: _Spec = c.DEFAULT_PINNED_PPOCR_V5_MODEL, config: _Cfg | None = None,
        _det_factory: Any = None, _rec_session_factory: Any = None) -> OnnxPpOcrEngine:
        resolved = resolve_default_ocr_model_dir() if model_dir is None else Path(model_dir)
        det_p, rec_p, chars = _verify_pinned_ocr_artifacts(resolved, spec)
        rt = _try(lambda: _init_runtimes(det_p, rec_p, spec.fingerprint, intra_op_threads,
                  _det_factory, _rec_session_factory), Exception, _UE, "ocr_engine_init_failed")
        return cls(spec, config or c.ReceiptOcrConfig(), rt, chars)
    @property
    def fingerprint(self) -> _Fp:
        return self._spec.fingerprint
    def _rec_quad(self, rgb: _U8, quad: _F32, poly: _Quad, w: int, h: int, top_ov: bool,
                  bot_ov: bool, *, pad_bg: bool = False, trim_hi: bool = False) -> _Line | None:
        rh, run, key = self._spec.fingerprint.rec_input_height, self._rec.run, self._rec_in
        if rh <= 0 or not (prep := _warp_and_prep_crop(rgb, quad, top_ov, bot_ov, pad_bg, trim_hi)):
            return None
        def _run(crop: _U8, rw: int) -> _F32:
            rc = np.asarray(cv2.resize(crop, (rw, rh)), np.float32) / 255.0
            return np.asarray(run(None, {key: rc.transpose(2, 0, 1)[None]})[0], np.float32)
        work, w_ink, t_ink = prep
        (wh, ww), prof = work.shape[:2], t_ink or _ink_profile(rgb, quad)
        if (full_rw := max(16, round(ww * rh / wh))) <= 560:
            return _decode_ctc_line(_run(work, full_rw), self._chars, quad, poly, w, h, prof)
        lpoly = _quad_subbox(quad, *prof[:4], w, h, poly) if prof[4] is not None else poly
        v0, v1, cols, parts = prof[2], prof[3], prof[4], []
        for sx0, sx1 in _segment_strip_xs(w_ink.sum(axis=0), ww, wh, rh):
            su0, su1 = sx0 / float(ww), sx1 / float(ww)
            sc = None if cols is None else cols[int(su0 * len(cols)) : max(1, int(su1 * len(cols)))]
            lg = _run(work[:, sx0:sx1], max(16, min(960, round((sx1 - sx0) * rh / wh))))
            if (obs := _decode_ctc_line(lg, self._chars, _bilerp_quad(quad, su0, su1, 0.0, 1.0),
                    _quad_subbox(quad, su0, su1, v0, v1, w, h, lpoly), w, h, (0., 1., v0, v1, sc))):
                parts.append(obs)
        return None if not parts else _Line(text=" ".join(o.text for o in parts), polygon=lpoly,
            confidence=min(1.0, max(0.0, round(sum(o.confidence for o in parts) / len(parts), 6))),
            bbox=_BBOX(lpoly, w, h), words=tuple(wd for o in parts for wd in o.words))
    def recognize_image(self, image_bytes: bytes, *, receipt_id: str | None = None) -> _Page:
        rgb, w, h, sha256 = _decode_and_normalize_image_bytes(image_bytes, self._cfg)
        raw = getattr(res := self._det(np.ascontiguousarray(rgb[:, :, ::-1])), "boxes", res)
        pl = [(o, _split_merged_quad(rgb, *o, w, h, f := []), bool(f and f[0])) for b in
              (() if raw is None else raw) if (o := _order_and_clamp_quad(b, w, h))]
        pl += [(o, _split_merged_quad(rgb, *o, w, h, f := []), bool(f and f[0])) for o in
        _detect_faint_boxes(self._det, rgb, [q for o, p, f in pl for q in ([o] if f else p)], w, h)]
        base, fbs = [q for _, ps, f in pl if not f for q in ps], [(o, ps) for o, ps, f in pl if f]
        b0, bf = [_BBOX(p, w, h) for _, p in base], [_BBOX(o[1], w, h) for o, _ in fbs]
        ls = [o for i, (sq, sp) in enumerate(base)
              if (o := self._rec_quad(rgb, sq, sp, w, h, *_ov(b0[i], [*b0, *bf], i)))]
        for fi, (orig, subs) in enumerate(fbs):
            ob, sb = [*b0, *bf[:fi], *bf[fi + 1 :]], [_BBOX(p, w, h) for _, p in subs]
            sl = [o for si, (sq, sp) in enumerate(subs) if (o := self._rec_quad(
                rgb, sq, sp, w, h, *_ov(sb[si], [*ob, *sb], len(ob) + si), pad_bg=True))]
            ls += (sl if _fb_ok(sl, len(subs), orig[1], ls) else [o0] if (o0 := self._rec_quad(
                rgb, *orig, w, h, *_ov(bf[fi], ob), trim_hi=any(_ov(bf[fi], ob, gap=3)))) else [])
        return _Page(image_sha256=sha256, image_width=w, image_height=h,
                     ocr_fingerprint_id=self._spec.fingerprint.fingerprint_id,
                     lines=tuple(sorted(ls, key=lambda ln: (ln.bbox[1], ln.bbox[0]))))
    def __repr__(self) -> str:
        return f"OnnxPpOcrEngine(fp={self._spec.fingerprint.fingerprint_id[:12]!r}, redacted=True)"
class PrecomputedOcrEngine:
    def __init__(self, fp: _Fp, by_sha256: dict[str, _Page], cfg: _Cfg) -> None:
        self._fp, self._by_sha256, self._cfg = fp, by_sha256, cfg
    @classmethod
    def from_files(cls, jsonl_path: Path, meta_path: Path, *, config: _Cfg | None = None,
                   expected_fingerprint: _Fp | None = None) -> PrecomputedOcrEngine:
        m_raw, j_raw = _try(lambda: (meta_path.read_bytes(), jsonl_path.read_bytes()),
                            OSError, _UE, "precomputed_read_failed")
        _req(m_raw[:3] != _UTF8_BOM and j_raw[:3] != _UTF8_BOM, _IE, "precomputed_bom")
        meta = _try(lambda: _Meta.model_validate_json(m_raw), _JSON_ERR, _IE, "precomputed_meta")
        _req(expected_fingerprint in (None, meta.fingerprint), _IE, "precomputed_fp_mismatch")
        _req(_sha(j_raw) == meta.transcripts_jsonl_sha256, _IE, "precomputed_jsonl_sha256")
        index, fp_id, val_p = {}, meta.fingerprint.fingerprint_id, _Page.model_validate_json
        for line in _try(lambda: j_raw.decode().splitlines(), _JSON_ERR, _IE, "precomputed_utf8"):
            tr = _try(lambda ln=line: val_p(ln), _JSON_ERR, _IE, "precomputed_row")
            _req(tr.ocr_fingerprint_id == fp_id and tr.image_sha256 not in index, _IE, "row_bad")
            index[tr.image_sha256] = tr
        _req(len(index) == meta.image_count, _IE, "precomputed_count_mismatch")
        _req(_sha("\n".join(sorted(index)).encode()) == meta.image_hashes_sha256, _IE, "hashes")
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
# fmt: on

__all__ = ["OnnxPpOcrEngine", "PrecomputedOcrEngine", "resolve_default_ocr_model_dir"]
