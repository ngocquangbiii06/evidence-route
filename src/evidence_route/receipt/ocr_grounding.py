"""Spatial 2-column OCR row merger, schema extraction, and pure-value bbox grounding (v3.4)."""

from __future__ import annotations

import math
import statistics
import unicodedata
from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import Any

from pydantic import Field

from evidence_route.contracts import ContractModel, NonEmptyStr
from evidence_route.receipt import fields as _rf
from evidence_route.receipt import ocr_contracts as _oc
from evidence_route.shared.text_norm import fold_1to1, fold_ascii, normalize_whitespace
from evidence_route.shared.untrusted_text import SENTENCE_INJECTION_PATTERNS, inspect_untrusted_text

_BBox = tuple[int, int, int, int]
_Tok = tuple[str, _BBox, _oc.QuadPolygon, float, int, int | None]
_Ln = tuple[int, _oc.OcrLineObservation, float, bool, bool, float, float]
_Grp = tuple[float, float, float, bool, list[_Ln]]
_Row = tuple[int, tuple[_Ln, ...], str, tuple[_Tok, ...], bool, bool]
_Lbl = tuple[_oc.OcrFieldName, int, str, bool]
_Nm = tuple[str, int | None, int | float | None, bool, int]
_Ctx = tuple[list[str], list[str], list[_BBox]]
# fmt: off
_CURR = frozenset({"vnd", "dong", "d", "k"})
_UNITS = frozenset({"cai", "hop", "ly", "chai", "goi", "bo", "chiec", "kg", "thang", "lan", "phan"})
_HDR_1 = frozenset({"stt", "tt", "sl", "dvt", "qty", "item", "price", "amount"})
_META_1 = frozenset({"dt", "sdt", "tel", "phone", "hotline", "fax", "email", "web", "receipt"})
_META_1 = _META_1 | frozenset({"invoice", "bill"})
_GUARD_1, _ADDR_TAIL, _XCH = (frozenset({"so", "ma", "ban", "quay", "gio", "dc"}),
    frozenset({"quan", "phuong", "tang", "lau", "phong", "ap", "khu", "so"}), "xX*" + chr(0xD7))
_ADDR_KW = _ADDR_TAIL | frozenset({"duong", "tinh", "huyen", "tp", "hcm"})
_HDR_2 = (("ten", "hang"), ("ten", "mon"), ("san", "pham"), ("dich", "vu"), ("hang", "hoa"),
    ("noi", "dung"), ("mat", "hang"), ("so", "luong"), ("don", "gia"), ("thanh", "tien"))
_FM: dict[str, _oc.OcrFieldName] = {"t": "total", "s": "subtotal", "d": "discount", "v": "vat",
    "x": "tax_code", "a": "date", "p": "payment_method", "n": "seller_name"}
_LABELS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("tong", "cong", "thanh", "toan"), "t"), (("tong", "tien", "thanh", "toan"), "t"),
    (("phuong", "thuc", "thanh", "toan"), "p"), (("hinh", "thuc", "thanh", "toan"), "p"),
    (("don", "vi", "ban", "hang"), "n"), (("ten", "don", "vi", "ban"), "n"),
    (("tong", "thanh", "toan"), "t"), (("cong", "tien", "hang"), "s"), (("tong", "cong"), "t"),
    (("tong", "tien", "hang"), "s"), (("tien", "thue", "gtgt"), "v"), (("ma", "so", "thue"), "x"),
    (("ngay", "hoa", "don"), "a"), (("ngay", "giao", "dich"), "a"), (("ngay", "chung", "tu"), "a"),
    (("don", "vi", "ban"), "n"), (("nha", "cung", "cap"), "n"), (("tong", "tien"), "t"),
    (("tam", "tinh"), "s"), (("giam", "gia"), "d"), (("chiet", "khau"), "d"),
    (("thue", "vat"), "v"), (("ngay", "lap"), "a"), (("ngay", "xuat"), "a"), (("ngay", "ban"), "a"),
    (("ngay", "gio"), "a"), (("thue", "gtgt"), "v"), (("phuong", "thuc"), "p"),
    (("hinh", "thuc"), "p"), (("nguoi", "ban"), "n"), (("cua", "hang"), "n"),
    (("vat",), "v"), (("mst",), "x"), (("ngay",), "a"), (("pttt",), "p"))
_FOOTER = (("xin", "cam", "on"), ("hen", "gap", "lai"), ("da", "thanh", "toan"), ("cam", "on"),
    ("tien", "khach"), ("tien", "thua"), ("bang", "chu"), ("ky", "ten"), ("ghi", "chu"))
_META = _FOOTER + (("nguoi", "mua", "hang"), ("nguoi", "ban", "hang"), ("phieu", "tinh", "tien"),
    ("phieu", "thanh", "toan"), ("so", "hoa", "don"), ("hoa", "don"), ("bien", "lai"),
    ("phieu", "thu"), ("dia", "chi"), ("dien", "thoai"), ("so", "hd"), ("ky", "hieu"),
    ("mau", "so"), ("ma", "hd"), ("khach", "hang"), ("thu", "ngan"), ("nhan", "vien"), ("luu", "y"))
_VAL_FN: dict[str, Callable[[str], Any]] = {"tax_code": _rf.parse_receipt_tax_code_token,
    "date": _rf.parse_receipt_date_token, "payment_method": _rf.parse_receipt_payment_token,
    "seller_name": _rf.sanitize_receipt_display_field}
class GroundedReceiptExtraction(ContractModel):
    receipt_id: NonEmptyStr
    receipt_payload: dict[str, Any]
    merged_ocr_lines: tuple[str, ...]
    raw_ocr_lines: tuple[str, ...]
    taint_detected: bool = False
    taint_signals: tuple[str, ...] = ()
    sanitized_taint_signals: tuple[str, ...] = ()
    field_regions: dict[str, _oc.ReceiptFieldRegion] = Field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    def __repr__(self) -> str:
        return (f"GroundedReceiptExtraction(id={self.receipt_id!r}, "
                f"lines={len(self.merged_ocr_lines)}, regions={len(self.field_regions)}, "
                f"taint={self.taint_detected}, redacted=True)")
    __str__ = __repr__
def _add_u(dst: list[str], x: str) -> None:
    if not any(e == x for e in dst):
        dst.append(x)
def _is_money(f: str) -> bool:
    return f == "total" or f == "subtotal" or f == "discount" or f == "vat"
def _to_int(v: Decimal | None) -> int | None:
    return int(v) if v is not None and v >= 0 and v == v.to_integral_value() else None
def _spans(f: str) -> list[tuple[int, int, str]]:
    s, i = "".join(c if (c.isascii() and c.isalnum()) else " " for c in f), 0
    return [(j := s.find(w, i), i := j + len(w), w) for w in s.split()]
def _words(s: str) -> tuple[str, ...]:
    return tuple(w for _, _, w in _spans(fold_ascii(s)))
def _detect_ocr_taint(text: str, sigs: list[str]) -> bool:
    hit, folded = False, fold_ascii(text)
    for cand in (text,) if folded == text else (text, folded):
        if (v := inspect_untrusted_text(cand)[1]).attack_detected:
            hit = True
            [_add_u(sigs, ly) for ly in (v.triggered_layers or ("layer0_pattern",))]
    return hit
def _inspect(text: str, sigs: list[str], warns: list[str]) -> tuple[bool, bool]:
    hit, (dc, lc) = _detect_ocr_taint(text, sigs), _rf.classify_display_sanitization(text)
    [_add_u(d, c) for f, d, c in ((dc, sigs, "layer0_pattern"),
                                  (lc, warns, "ocr_field_truncated")) if f]
    return hit, dc or lc
def _inspect_line(ln: _oc.OcrLineObservation, ctx: _Ctx) -> tuple[bool, bool]:
    jw = " ".join(normalize_whitespace(w.text) for w in ln.words).strip()
    xs: list[tuple[str, tuple[_BBox, ...]]] = [(ln.text, (ln.bbox,)), *((w.text, (w.bbox,))
        for w in ln.words)] + ([(jw, tuple(w.bbox for w in ln.words))]
        if jw and jw != normalize_whitespace(ln.text) else [])
    ps = [p for txt, bbs in xs if any(p := _inspect(txt, ctx[0], ctx[1]))
          and (ctx[2].extend((*bbs, ln.bbox)) or True)]
    return any(p[0] for p in ps), any(p[1] for p in ps)
def _pair_taint(a: str, b: str, ta: bool, tb: bool, sigs: list[str]) -> bool:
    if not ta and not tb:
        return _detect_ocr_taint(f"{a} {b}", sigs)
    fa = fold_ascii(a)
    return any(m.start() < len(fa) and m.end() > len(fa) + 1 for p in SENTENCE_INJECTION_PATTERNS
               for m in p.finditer(f"{fa} {fold_ascii(b)}")) and (
        _detect_ocr_taint(f"{a} {b}", sigs) or True)
def _page_slope(lines: Sequence[_oc.OcrLineObservation]) -> float:
    sl = [(ln.polygon[1][1] - ln.polygon[0][1]) / float(ln.polygon[1][0] - ln.polygon[0][0])
          for ln in lines if ln.polygon[1][0] - ln.polygon[0][0] >= 60]
    return max(-0.25, min(0.25, float(statistics.median(sl)))) if sl else 0.0
def _mk_grp(ms: list[_Ln]) -> _Grp:
    n = float(len(ms))
    return (sum(m[2] for m in ms) / n, sum(m[5] for m in ms) / n,
            sum(m[6] for m in ms) / n, any(m[3] or m[4] for m in ms), ms)
def _x_disjoint(a: Sequence[_Ln], b: Sequence[_Ln]) -> bool:
    return all(max(0, min(u[1].bbox[2], v[1].bbox[2]) - max(u[1].bbox[0], v[1].bbox[0]))
        <= 0.35 * min(u[1].bbox[2] - u[1].bbox[0], v[1].bbox[2] - v[1].bbox[0])
        for u in a for v in b)
def _pair_cost(a: _Grp, b: _Grp, y_tol: float, cross: bool) -> float | None:
    if (a[3] != b[3]) != cross or (cross and len(b[4] if a[3] else a[4]) != 1):
        return None
    dy, ha, hb = abs(a[0] - b[0]), max(1.0, a[2] - a[1]), max(1.0, b[2] - b[1])
    tol, v_ov = max(y_tol, 0.62 * min(ha, hb)), max(0.0, min(a[2], b[2]) - max(a[1], b[1]))
    v_iou = v_ov / max(1.0, max(a[2], b[2]) - min(a[1], b[1]))
    ys = [m[2] for m in (*a[4], *b[4])]
    bad_x = dy > tol or v_ov <= 0.0 or max(ys) - min(ys) > 1.35 * tol or not _x_disjoint(a[4], b[4])
    bad_c = cross and (dy > 0.35 * min(ha, hb) or min(ha, hb) < 0.6 * max(ha, hb) or v_iou < 0.5)
    return None if (bad_x or bad_c) else dy / max(tol, 1.0) + 0.5 * (1.0 - v_iou)
def _group_lines(lines: Sequence[_Ln], y_tol: float) -> list[list[_Ln]]:
    grps = [_mk_grp([it]) for it in sorted(lines, key=lambda a: (a[2], a[1].bbox[0]))]
    for cross in (False, True):
        while (best := min(((c, i, j) for i in range(len(grps)) for j in range(i + 1, len(grps))
                if (c := _pair_cost(grps[i], grps[j], y_tol, cross)) is not None), default=None)):
            _, i, j = best
            grps[i] = _mk_grp([*grps[i][4], *grps.pop(j)[4]])
    return [g[4] for g in sorted(grps, key=lambda g: g[0])]
def _build_rows(tr: _oc.OcrPageTranscript, cfg: _oc.ReceiptOcrConfig,
                ctx: _Ctx) -> tuple[list[_Row], float]:
    sigs, warns, forb, slope = *ctx, _page_slope(tr.lines)
    ann = [(i, ln, 0.5 * (lo + hi), *_inspect_line(ln, ctx), lo, hi)
           for i, ln in enumerate(tr.lines)
           for ys in (sorted(pt[1] - slope * pt[0] for pt in ln.polygon),)
           for lo, hi in ((0.5 * (ys[0] + ys[1]), 0.5 * (ys[2] + ys[3])),)]
    yt = max(cfg.row_merge_y_ratio, 0.62) * (float(statistics.median(
        0.5 * (math.hypot(p[3][0] - p[0][0], p[3][1] - p[0][1])
               + math.hypot(p[2][0] - p[1][0], p[2][1] - p[1][1]))
        for a in ann for p in (a[1].polygon,))) if ann else 24.0)
    rows: list[_Row] = []
    for ri, ms in enumerate(_group_lines(ann, yt)):
        om = tuple(sorted(ms, key=lambda m: (m[1].bbox[0], m[1].bbox[1])))
        txt = " ".join(normalize_whitespace(m[1].text) for m in om).strip()
        bs, (t0, n0) = [m[1].bbox for m in om], _inspect(txt, sigs, warns)
        rt, rn = t0 or any(m[3] for m in om), n0 or any(m[4] for m in om)
        if rt or rn:
            forb.extend(((min(b[0] for b in bs), min(b[1] for b in bs),
                          max(b[2] for b in bs), max(b[3] for b in bs)), *bs))
        toks = tuple((w.text, w.bbox, w.polygon, w.confidence, it[0], wi) for it in om for wi, w in
            (sorted(enumerate(it[1].words), key=lambda p: (p[1].bbox[0], p[1].bbox[1]))
             if it[1].words else ((None, it[1]),)))
        rows.append((ri, om, txt, toks, rt, rn))
    for i in range(len(rows) - 1):
        if not (rows[i][4] and rows[i + 1][4]) and _pair_taint(
            rows[i][2], rows[i + 1][2], rows[i][4], rows[i + 1][4], sigs):
            for k in (i, i + 1):
                if not rows[k][4]:
                    rows[k], bs = (*rows[k][:4], True, rows[k][5]), [m[1].bbox for m in rows[k][1]]
                    forb.extend(((min(b[0] for b in bs), min(b[1] for b in bs),
                                  max(b[2] for b in bs), max(b[3] for b in bs)), *bs))
    _detect_ocr_taint("\n".join(r[2] for r in rows), sigs)
    return rows, slope
def _skip_pct(f: str, pos: int) -> int:
    s = f[pos:].lstrip()
    par, inn = s[:1] == "(", s[1:].lstrip() if s[:1] == "(" else s
    i = inn.find("%")
    num = inn[:i].strip().replace(",", ".") if 0 < i <= 8 else ""
    aft = inn[i + 1 :].lstrip() if par else inn[i + 1 :]
    ok = (bool(num) and num.count(".") <= 1 and all(c.isdigit() or c == "." for c in num)
          and any(c.isdigit() for c in num) and not (par and aft[:1] != ")"))
    return len(f) - len(aft) + int(par) if ok else pos
def _match_pfx(ws: tuple[str, ...], a2: str) -> tuple[_oc.OcrFieldName, int] | None:
    for p, c in _LABELS:
        if ws[: len(p)] == p:
            return _FM[c], len(p)
    if ws[:2] == ("thanh", "toan"):
        return ("payment_method", 2) if _rf.parse_receipt_payment_token(a2) is not None else (
            ("total", 2) if _rf.parse_receipt_amount_token(a2) is not None else None)
    return ("date", 2) if ws[:2] == ("thoi", "gian") and _rf.parse_receipt_date_token(a2) else None
def _accept_val(fn: _oc.OcrFieldName, wc: int, val: str, pct: bool) -> bool:
    if _is_money(fn):
        fv = fold_ascii(val)
        cv = (fv[_skip_pct(fv, 0) :] if pct else fv).lstrip()
        return bool(cv) and (cv[0].isdigit() or (cv[0] in "+-" and cv[1:].lstrip()[:1].isdigit()))
    return val[:1].isdigit() if (fn == "tax_code" or fn == "date") else (
        fn == "payment_method" and (wc >= 4 or _rf.parse_receipt_payment_token(val) is not None))
def _match_label(row: _Row) -> _Lbl | None:
    nfc = unicodedata.normalize("NFC", row[2])
    f, sp = fold_1to1(nfc), _spans(fold_1to1(nfc))
    ws = tuple(w for _, _, w in sp)
    a2 = nfc[sp[1][1] :].lstrip(" :") if len(sp) >= 2 else ""
    if not sp or (hit := _match_pfx(ws, a2)) is None:
        return None
    fn, wc, pct = hit[0], hit[1], hit[0] == "discount" or hit[0] == "vat"
    pos = _skip_pct(f, sp[wc - 1][1]) if pct else sp[wc - 1][1]
    pos += len(f[pos:]) - len(f[pos:].lstrip())
    colon = f[pos : pos + 1] == ":"
    if not colon and pos < len(f) and not f[pos - 1 : pos].isspace():
        return None
    val = nfc[pos + int(colon) :].strip()
    lok = len(row[1]) >= 2 and any(
        tuple(w for m in row[1][:k] for w in _words(m[1].text)) == ws[:wc]
        for k in range(1, len(row[1])))
    return (fn, wc, val, pct) if (colon or lok or _accept_val(fn, wc, val, pct)) else None
def _extract_time(text: str) -> str | None:
    ts = "".join(c if (c.isalnum() or c in ":.") else " " for c in fold_ascii(text)).split()
    for i, raw_t in enumerate(ts):
        a, b = (t := raw_t.rstrip(".")).split(":" if ":" in t else "h", 1) if (
            ":" in raw_t or "h" in raw_t) else ("", "")
        tl, nxt = b[2:], (ts[i + 1 : i + 2] or [""])[0]
        m = (tl if tl and tl[0] != ":" else nxt).replace(".", "")
        if not (a.isdigit() and len(a) <= 2 and b[:2].isdigit()) or (
            tl and tl[0] != ":" and m != "am" and m != "pm"):
            continue
        hr, mn = int(a), int(b[:2])
        if m == "am" or m == "pm":
            hr = (hr % 12 + (12 if m == "pm" else 0)) if 1 <= hr <= 12 else -1
        if 0 <= hr <= 23 and 0 <= mn <= 59:
            return f"{hr:02d}:{mn:02d}"
    return None
def _is_meta_or_hdr(row: _Row) -> bool:
    w = _words(row[2])
    if not w or w[0] in _META_1 or any(w[: len(p)] == p for p in _META):
        return True
    if w[0] in _GUARD_1 and (fold_ascii(row[2]).lstrip()[len(w[0]) :].lstrip()[:1] == ":"
                             or (len(w) > 1 and w[1].isdigit())):
        return True
    hits = sum(x in _HDR_1 for x in w) + sum(
        any((w[i], w[i + 1]) == bg for bg in _HDR_2) for i in range(len(w) - 1))
    return hits >= 2 and not any(
        _rf.parse_receipt_amount_token(t) is not None for t in row[2].split()[-2:])
def _has_unit_one(lines: Sequence[str]) -> bool:
    for ln in lines:
        ts = "".join(c if c.isalnum() or c in ".," else " " for c in fold_ascii(ln)).split()
        if any((s := t.rstrip(".,")).lstrip("0") == "1" and s.isdigit()
               and (ts[i + 1 : i + 2] or [""])[0] not in _CURR for i, t in enumerate(ts)):
            return True
    return False
def _parse_qty(tok: str) -> int | float | None:
    s = tok.strip().strip(_XCH).strip().replace(",", ".")
    if (not s or s.count(".") > 1 or not all(c.isdigit() or c == "." for c in s)
        or not any(c.isdigit() for c in s) or ("." in s and len(s.split(".")[1]) == 3)):
        return None
    d = Decimal(s)
    return (int(d) if d == d.to_integral_value() else float(d)) if 0 < d <= 100_000 else None
def _item_split(text: str) -> tuple[list[str], list[_Nm]]:
    ps: list[str] = []
    for tok in _rf.split_item_tokens(text):
        ft = fold_ascii(tok)
        if ps and (ft in _CURR or ft == chr(0x20AB)) and ps[-1][-1:].isdigit():
            ps[-1] += f" {tok}"
        else:
            ps.append(tok)
    f0 = ps[0].rstrip(".)") if len(ps) >= 2 else ""
    ps = ps[1:] if f0.isdigit() and 1 <= int(f0) <= 999 and any(c.isalpha() for c in ps[1]) else ps
    nums, cut, saw_x = [], len(ps), False
    while cut > 0:
        tok = ps[(cut := cut - 1)]
        if len(tok) == 1 and tok in _XCH:
            saw_x = True
            continue
        if nums and fold_ascii(tok) in _UNITS and cut > 0 and _parse_qty(ps[cut - 1]):
            continue
        m, q = _rf.parse_exact_receipt_money(tok), _parse_qty(tok)
        if m is None and q is None:
            return ps, nums[::-1]
        nums.append((tok, m, q, saw_x, cut))
        saw_x = False
    return ps, nums[::-1]
def _parse_item(row: _Row, *, dq: int | None, ctx: _Ctx | None = None) -> dict[str, Any] | None:
    if row[4] or _is_meta_or_hdr(row):
        return None
    hc = _rf.has_currency_token
    rt = unicodedata.normalize("NFC", row[1][1][1].text).strip() if len(row[1]) == 2 else ""
    ra = _rf.parse_exact_receipt_money(rt) if rt else None
    if ra is not None and (ra >= 100 or hc(rt) or ra == 0):
        ps, nl = _item_split(unicodedata.normalize("NFC", row[1][0][1].text))
        res = (None if ra == 0 and not hc(rt) and len(nl) < 2 else
               _rf.resolve_item_nums([*nl, (rt, ra, _parse_qty(rt), False, len(ps))], dq, 2))
    else:
        ps, nums = _item_split(unicodedata.normalize("NFC", row[2]))
        res = _rf.resolve_item_nums(nums, dq, len(row[1]))
    if not isinstance(res, tuple):
        if res == "ambiguous" and ctx is not None:
            _add_u(ctx[1], "ocr_item_columns_ambiguous")
        return {"name": "_"} if res == "ambiguous" and ctx is None else None
    qv, uv, amt, cut = res
    raw_nm = " ".join(ps[: cut - int(cut > 1 and fold_ascii(ps[cut - 1]) in _UNITS)]).strip(" -:|")
    if ctx is not None and _inspect(raw_nm, ctx[0], ctx[1])[1]:
        ctx[2].extend(m[1].bbox for m in row[1])
    if (not (nm := _rf.sanitize_receipt_display_field(raw_nm)) or not any(c.isalpha() for c in nm)
        or (qv is None and not hc(row[2]) and (nw := _words(nm)) and nw[-1] in _ADDR_TAIL)):
        return None
    return {"name": nm, "quantity": qv, "unit_price": uv, "amount": amt}
def _seller_text_ok(s: str) -> bool:
    w = _words(s)
    return (any(c.isalpha() for c in s) and "@" not in s and not ("," in s and _ADDR_KW & set(w))
            and not (w and (w[0] == "www" or (w[0] in _ADDR_KW and any(c.isdigit() for c in s))
                            or (w[0].isdigit() and ("," in s or len(w) >= 4)))))
def _sub_row(r: _Row, cl: list[_Ln]) -> _Row:
    t = " ".join(normalize_whitespace(m[1].text) for m in cl).strip()
    return (r[0], tuple(cl), t, tuple(x for x in r[3] if x[4] in {m[0] for m in cl}), r[4], r[5])
def _row_seller_clusters(r: _Row, mx: int, iw: int) -> tuple[list[_Row], bool, float, float]:
    ry, rh = sum(m[2] for m in r[1]) / len(r[1]), sum(m[6] - m[5] for m in r[1]) / len(r[1])
    gap, cls, body, seen = max(int(2.0 * rh), int(0.08 * iw)), [[r[1][0]]], [], False
    for m in r[1][1:]:
        cls.append([m]) if m[1].bbox[0] - cls[-1][-1][1].bbox[2] >= gap else cls[-1].append(m)
    for cl in cls:
        sub = r if len(cls) == 1 else _sub_row(r, cl)
        if not _is_meta_or_hdr(sub) and _seller_text_ok(sub[2]):
            seen = True if sub[1][0][1].bbox[0] >= mx else (body.append(sub) or seen)
    return body, seen, ry, rh
def _find_seller(rows: Sequence[_Row], lb: set[int], end: int, iw: int) -> tuple[_Row | None, bool]:
    mx, cands, m_seen = int(0.45 * iw), [], False
    for r in rows[:end]:
        if r[0] in lb or _is_meta_or_hdr(r):
            continue
        if _parse_item(r, dq=1):
            break
        body, seen, ry, rh = _row_seller_clusters(r, mx, iw)
        m_seen = m_seen or seen
        if body and r[4] and not cands:
            return None, False
        cands.extend((sub, ry, rh) for sub in body if not r[4])
    amb = any(s[0] == cands[0][0][0] or abs(y - cands[0][1]) <= 0.6 * max(1.0, min(cands[0][2], h))
              for s, y, h in cands[1:])
    return (cands[0][0], False) if cands and not amb else (None, amb or m_seen)
def _pure_sep(text: str, *, pct: bool) -> bool:
    r = (f := fold_ascii(text).strip())[(_skip_pct(f, 0) if pct else 0) :].strip()
    return not r or all(not c.isalnum() for c in r)
def _pick_val(fn: _oc.OcrFieldName, toks: Sequence[_Tok], target: Any) -> list[_Tok] | None:
    if not toks or fn == "seller_name":
        return list(toks) if toks else None
    s = toks[:5] if fn == "date" else toks
    return next((list(s[:k]) for k in range(len(s), 0, -1)
        if _rf.is_exact_receipt_field_span(fn, " ".join(t[0] for t in s[:k]), target)), None)
def _split_val(row: _Row, lb: _Lbl | None, target: Any) -> list[_Tok] | None:
    if lb is None:
        return list(row[3]) or None
    used, vs = 0, -1
    for i, tok in enumerate(row[3]):
        sp, need = _spans(f := fold_ascii(tok[0])), lb[1] - used
        if len(sp) < need:
            used += len(sp)
            continue
        vs = (i + 1) if _pure_sep(f[sp[need - 1][1] :] if need > 0 else f, pct=lb[3]) else -1
        break
    while 0 <= vs < len(row[3]) and _pure_sep(row[3][vs][0], pct=lb[3]):
        vs += 1
    return _pick_val(lb[0], row[3][vs:], target) if vs >= 0 else None
def _merge_sel_quad(sel: Sequence[_Tok], slope: float, w: int, h: int) -> _oc.QuadPolygon:
    bs = [t[1] for t in sel] if sel else [(0, 0, 0, 0)]
    aabb: _oc.QuadPolygon = ((x0 := min(b[0] for b in bs), y0 := min(b[1] for b in bs)),
        (x1 := max(b[2] for b in bs), y0), (x1, y1 := max(b[3] for b in bs)), (x0, y1))
    if len(sel) <= 1 or abs(slope) < 1e-4:
        return sel[0][2] if len(sel) == 1 else aabb
    dx, dy = (inv := 1.0 / math.hypot(1.0, slope)), slope * inv
    us = [p[0] * dx + p[1] * dy for t in sel for p in t[2]]
    vs = [p[1] * dx - p[0] * dy for t in sel for p in t[2]]
    u0, u1, v0, v1 = min(us), max(us), min(vs), max(vs)
    q = [(max(0, min(w, int(round(u * dx - v * dy)))), max(0, min(h, int(round(u * dy + v * dx)))))
         for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
    return (q[0], q[1], q[2], q[3]) if _oc.is_valid_non_self_intersecting_quad(
        (q[0], q[1], q[2], q[3])) else aabb
def _ground_region(rid: str, fn: _oc.OcrFieldName, obs: tuple[_Row, _Lbl | None, Any],
    tr: _oc.OcrPageTranscript, cfg: _oc.ReceiptOcrConfig, forb: Sequence[_BBox],
    warns: list[str], slope: float = 0.0) -> _oc.ReceiptFieldRegion | None:
    if obs[0][4] or obs[0][5]:
        return None
    sel = _split_val(obs[0], obs[1], obs[2])
    if (sel and len({t[4] for t in sel}) == 1 and (ln := tr.lines[li := sel[0][4]]).words
        and len(sel) == len(ln.words) and _rf.is_exact_receipt_field_span(fn, ln.text, obs[2])):
        sel = [(ln.text, ln.bbox, ln.polygon, ln.confidence, li, None)]
    q = _merge_sel_quad(sel or (), slope, tr.image_width, tr.image_height)
    bb = _oc.polygon_to_clamped_bbox(q, tr.image_width, tr.image_height) if sel else (0, 0, 0, 0)
    if not (sel and _oc.is_valid_non_self_intersecting_quad(q) and bb[0] < bb[2] and bb[1] < bb[3]):
        _add_u(warns, f"ocr_bbox_ambiguous:{fn}")
        return None
    conf = round(sum(t[3] * len(t[0]) for t in sel) / sum(len(t[0]) for t in sel), 6)
    if conf < (cfg.min_text_confidence if fn == "seller_name" or fn == "payment_method"
               else cfg.min_numeric_confidence):
        _add_u(warns, f"ocr_low_confidence:{fn}")
    p, w, h = cfg.crop_padding_px, tr.image_width, tr.image_height
    pad = (max(0, bb[0] - p), max(0, bb[1] - p), min(w, bb[2] + p), min(h, bb[3] + p))
    if any(_oc.boxes_overlap(pad, fb) for fb in forb):
        return None
    sl, sk = {t[4] for t in sel}, {(t[4], t[5]) for t in sel}
    if any((li not in sl and _oc.polygons_intersect(q, ln.polygon)) or (li in sl
        and (li, None) not in sk and any((li, wi) not in sk and _oc.polygons_intersect(q, w.polygon)
        for wi, w in enumerate(ln.words))) for li, ln in enumerate(tr.lines)):
        _add_u(warns, f"ocr_bbox_ambiguous:{fn}")
        return None
    return _oc.ReceiptFieldRegion(receipt_id=rid, field_name=fn, evidence_id=f"EV_REC_{rid}_{fn}",
        page=1, bbox=bb, polygon=q, image_width=tr.image_width, image_height=tr.image_height,
        confidence=conf, image_sha256=tr.image_sha256, ocr_fingerprint_id=tr.ocr_fingerprint_id)
def _collect_obs(rows: Sequence[_Row], img_w: int, ctx: _Ctx) -> tuple[
    dict[_oc.OcrFieldName, list[tuple[_Row, _Lbl | None, Any]]], set[int], int, str | None]:
    obs: dict[_oc.OcrFieldName, list[tuple[_Row, _Lbl | None, Any]]] = {}
    labeled, end, itime, s_taint = set(), len(rows), None, False
    for r in rows:
        if (lb := _match_label(r)) is not None:
            labeled.add(r[0])
            end = min(end, r[0]) if _is_money(lb[0]) else end
            if lb[0] == "seller_name" and r[4]:
                s_taint = True
                continue
            if lb[0] == "seller_name" and _inspect(lb[2], ctx[0], ctx[1])[1]:
                ctx[2].extend(m[1].bbox for m in r[1])
                r = (*r[:5], True)
            itime = _extract_time(lb[2]) if lb[0] == "date" and itime is None else itime
            val = (_to_int(_rf.parse_receipt_amount_token(lb[2], allow_leading_pct=lb[3]))
                   if _is_money(lb[0]) else _VAL_FN[lb[0]](lb[2]))
            obs.setdefault(lb[0], []).append((r, lb, val))
        else:
            w = _words(r[2])
            end = min(end, r[0]) if any(w[: len(p)] == p for p in _FOOTER) else end
            if itime is None and (w[:1] == ("gio",) or w[:2] == ("thoi", "gian")):
                itime = _extract_time(r[2])
    sr, s_amb = ((None, False) if s_taint or obs.get("seller_name")
                 else _find_seller(rows, labeled, end, img_w))
    if s_amb:
        _add_u(ctx[1], "ocr_bbox_ambiguous:seller_name")
    if sr is not None and (sn := _rf.sanitize_receipt_display_field(sr[2])) is not None:
        labeled.add(sr[0])
        obs["seller_name"] = [(sr, None, sn)]
    return obs, labeled, end, itime
def extract_and_ground_receipt(receipt_id: str, transcript: _oc.OcrPageTranscript,
    config: _oc.ReceiptOcrConfig | None = None) -> GroundedReceiptExtraction:
    """Merge horizontal OCR rows, extract vireceipt v1.0 JSON, and ground pure-value bboxes."""
    cfg, sigs, forb, warns = config or _oc.ReceiptOcrConfig(), [], [], []
    cx: _Ctx = (sigs, warns, forb)
    rows, slope = _build_rows(transcript, cfg, cx)
    merged = tuple(r[2] for r in rows)
    obs, lbl, end, itime = _collect_obs(rows, transcript.image_width, cx)
    v: dict[_oc.OcrFieldName, Any] = dict.fromkeys(_oc.CANONICAL_OCR_FIELD_NAMES)
    regions: dict[str, _oc.ReceiptFieldRegion] = {}
    for fn in _oc.CANONICAL_OCR_FIELD_NAMES:
        if not (es := obs.get(fn)):
            continue
        if len({e[2] for e in es}) > 1:
            [_add_u(warns, m) for m in (f"ocr_duplicate_label:{fn}", f"ocr_bbox_ambiguous:{fn}")]
        elif es[0][2] is None:
            _add_u(warns, f"ocr_bbox_ungrounded:{fn}")
        else:
            v[fn] = es[0][2]
            if (reg := _ground_region(receipt_id, fn, es[0], transcript, cfg, forb, warns, slope)):
                regions[fn] = reg
    rc, mn = {k: r.confidence for k, r in regions.items()}, cfg.min_numeric_confidence
    if ((s := v["subtotal"]) is not None and (t := v["total"]) is not None
        and rc.get("subtotal", -1.0) >= mn <= rc.get("total", -1.0)
        and s - (v["discount"] or 0) + (v["vat"] or 0) == t):
        drop = {f"ocr_low_confidence:{k}" for a, b in (("v", "d"), ("d", "v"))
            if v[k := _FM[a]] == 0 and rc.get(k, -1.0) >= 0.75 and (lb := obs[k][0][1]) is not None
            and (f := fold_ascii(lb[2])) and sum(c.isdigit() for c in f[_skip_pct(f, 0) :]) == 1
            and (v[ot := _FM[b]] is None or rc.get(ot, -1.0) >= (0.75 if v[ot] == 0 else mn))}
        warns[:] = [w for w in warns if not any(w == d for d in drop)]
    dq = 1 if _has_unit_one(merged) else None
    items = [it for r in rows[:end] if r[0] not in lbl and (it := _parse_item(r, dq=dq, ctx=cx))]
    payload: dict[str, Any] = {"schema_version": "1.0", "currency": "VND", "items": items,
        "issued_at": {"date": v["date"], "time": itime}, "subtotal": v["subtotal"],
        "discount": v["discount"], "vat": v["vat"], "total": v["total"],
        "payment_method": v["payment_method"], "seller": {
            "name": v["seller_name"], "address": None, "phone": None, "tax_code": v["tax_code"]}}
    return GroundedReceiptExtraction(receipt_id=receipt_id, receipt_payload=payload,
        merged_ocr_lines=merged, raw_ocr_lines=tuple(ln.text for ln in transcript.lines),
        taint_detected=bool(sigs), taint_signals=tuple(sigs),
        sanitized_taint_signals=(_rf.SANITIZER_TAINT_TRIGGER,) if sigs else (),
        field_regions=regions, warnings=tuple(warns))
# fmt: on
