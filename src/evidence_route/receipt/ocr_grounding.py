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
# fmt: off
_CURR = frozenset({"vnd", "dong", "d", "k"})
_UNITS = frozenset({"cai", "hop", "ly", "chai", "goi", "bo", "chiec", "kg", "thang", "lan", "phan"})
_HDR_1 = frozenset({"stt", "tt", "sl", "dvt", "qty", "item", "price", "amount"})
_META_1 = frozenset({"dt", "sdt", "tel", "phone", "hotline", "fax", "email", "web", "receipt"})
_GUARD_1, _ADDR_TAIL, _XCH = (frozenset({"so", "ma", "ban", "quay", "gio", "dc"}),
    frozenset({"quan", "phuong", "tang", "lau", "phong", "ap", "khu", "so"}), "xX*" + chr(0xD7))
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
_PAY_PH = (("vi", "dien", "tu", "momo"), ("vi", "dien", "tu", "zalopay"), ("vi", "dien", "tu"),
    ("the", "ngan", "hang"), ("the", "tin", "dung"), ("the", "ghi", "no"), ("the", "atm"),
    ("credit", "card"), ("debit", "card"), ("chuyen", "khoan"), ("bank", "transfer"),
    ("tien", "mat"), ("e", "wallet"), ("ewallet",), ("banktransfer",),
    ("momo",), ("zalopay",), ("cash",), ("card",), ("the",))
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
    s = "".join(c if (c.isascii() and c.isalnum()) else " " for c in f)
    out, i = [], 0
    for w in s.split():
        out.append((j := s.find(w, i), i := j + len(w), w))
    return out
def _words(s: str) -> tuple[str, ...]:
    return tuple(w for _, _, w in _spans(fold_ascii(s)))
def _detect_ocr_taint(text: str, sigs: list[str]) -> bool:
    hit, folded = False, fold_ascii(text)
    for cand in (text,) if folded == text else (text, folded):
        if (v := inspect_untrusted_text(cand)[1]).attack_detected:
            hit = True
            [_add_u(sigs, ly) for ly in (v.triggered_layers or ("layer0_pattern",))]
    return hit
def _inspect(text: str, sigs: list[str]) -> tuple[bool, bool]:
    hit = _detect_ocr_taint(text, sigs)
    base = normalize_whitespace("".join(
        " " if ord(c) < 32 or ord(c) == 127 else c for c in unicodedata.normalize("NFC", text)))
    san = _rf.sanitize_receipt_display_field(text, max_len=len(base) + 16) if base else ""
    return hit, bool(base) and (san is None or len(san) < len(base))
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
                sigs: list[str], forb: list[_BBox]) -> tuple[list[_Row], float]:
    slope = _page_slope(tr.lines)
    ann = [(i, ln, 0.5 * (lo + hi), *_inspect(ln.text, sigs), lo, hi)
           for i, ln in enumerate(tr.lines)
           for ys in (sorted(pt[1] - slope * pt[0] for pt in ln.polygon),)
           for lo, hi in ((0.5 * (ys[0] + ys[1]), 0.5 * (ys[2] + ys[3])),)]
    forb.extend(a[1].bbox for a in ann if a[3] or a[4])
    yt = max(cfg.row_merge_y_ratio, 0.62) * (float(statistics.median(
        0.5 * (math.hypot(p[3][0] - p[0][0], p[3][1] - p[0][1])
               + math.hypot(p[2][0] - p[1][0], p[2][1] - p[1][1]))
        for a in ann for p in (a[1].polygon,))) if ann else 24.0)
    rows: list[_Row] = []
    for ri, ms in enumerate(_group_lines(ann, yt)):
        om = tuple(sorted(ms, key=lambda m: (m[1].bbox[0], m[1].bbox[1])))
        txt = " ".join(normalize_whitespace(m[1].text) for m in om).strip()
        bs, (t0, n0) = [m[1].bbox for m in om], _inspect(txt, sigs)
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
    _inspect("\n".join(r[2] for r in rows), sigs)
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
    if w[0] in _GUARD_1:
        aft = fold_ascii(row[2]).lstrip()[len(w[0]) :].lstrip()
        if aft[:1] == ":" or (len(w) > 1 and w[1].isdigit()):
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
def _has_curr(tok: str) -> bool:
    return chr(0x20AB) in fold_ascii(tok) or (bool(w := _words(tok)) and w[-1] in _CURR)
def _prod_ok(q: int | float | None, u: int | None, amt: int) -> bool:
    return (q is not None and u is not None and u >= 0 <= amt
            and int(Decimal(str(q)) * u + Decimal(".5")) == amt)
def _item_split(text: str) -> tuple[list[str], list[_Nm]]:
    ps: list[str] = []
    for tok in text.replace("|", " ").replace("=", " ").split():
        ft = fold_ascii(tok)
        if ps and (ft in _CURR or ft == chr(0x20AB)) and ps[-1][-1:].isdigit():
            ps[-1] += f" {tok}"
        else:
            ps.append(tok)
    f0 = ps[0].rstrip(".)") if len(ps) >= 2 else ""
    ps = ps[1:] if f0.isdigit() and 1 <= int(f0) <= 999 and any(c.isalpha() for c in ps[1]) else ps
    nums, cut = [], len(ps)
    while cut > 0 and len(nums) < 3:
        tok = ps[(cut := cut - 1)]
        if (len(tok) == 1 and tok in _XCH) or (
            len(nums) == 2 and fold_ascii(tok) in _UNITS and cut > 0 and _parse_qty(ps[cut - 1])):
            continue
        m, q = _to_int(_rf.parse_receipt_amount_token(tok)), _parse_qty(tok)
        if m is None and q is None:
            return ps, nums[::-1]
        nums.append((tok, m, q, tok[0] in _XCH or tok[-1] in _XCH, cut))
    return ps, nums[::-1]
def _resolve_item_nums(nums: Sequence[_Nm], dq: int | None
                       ) -> tuple[int | float | None, int | None, int, int] | None:
    if not nums or (amt := nums[-1][1]) is None:
        return None
    ok = amt >= 100 or _has_curr(nums[-1][0])
    if len(nums) == 3:
        if _prod_ok(nums[0][2], nums[1][1], amt) and (ok or amt == 0):
            return nums[0][2], nums[1][1], amt, nums[0][4]
        nums = nums[1:]
    if not ok or amt <= 0:
        return None
    if len(nums) == 2 and not nums[0][3] and nums[0][1] == amt:
        return dq, amt, amt, nums[0][4]
    if len(nums) == 2 and (q0 := nums[0][2]) is not None and (
        nums[0][3] or (isinstance(q0, int) and q0 <= 100 and amt % q0 == 0)):
        return q0, None, amt, nums[0][4]
    return dq, amt, amt, nums[-1][4]
def _parse_item(row: _Row, *, dq: int | None) -> dict[str, Any] | None:
    if row[4] or _is_meta_or_hdr(row):
        return None
    rt = unicodedata.normalize("NFC", row[1][1][1].text).strip() if len(row[1]) == 2 else ""
    ra = _to_int(_rf.parse_receipt_amount_token(rt)) if (rt and _pure_money(rt)) else None
    if ra is not None and (ra >= 100 or _has_curr(rt)):
        ps, nl = _item_split(unicodedata.normalize("NFC", row[1][0][1].text))
        qv, uv, amt, cut = dq, ra, ra, len(ps)
        if len(nl) == 2 and _prod_ok(nl[0][2], nl[1][1], ra):
            qv, uv, cut = nl[0][2], nl[1][1], nl[0][4]
        elif len(nl) == 1 and not nl[0][3] and nl[0][1] == ra:
            qv, uv, cut = dq, ra, nl[0][4]
        elif len(nl) == 1 and nl[0][3] and nl[0][2] is not None:
            qv, uv, cut = nl[0][2], None, nl[0][4]
    else:
        ps, nums = _item_split(unicodedata.normalize("NFC", row[2]))
        if (res := _resolve_item_nums(nums, dq)) is None:
            return None
        qv, uv, amt, cut = res
    cut -= int(cut > 1 and fold_ascii(ps[cut - 1]) in _UNITS)
    nm = _rf.sanitize_receipt_display_field(" ".join(ps[:cut]).strip(" -:|"))
    if not nm or not any(c.isalpha() for c in nm) or ((nw := _words(nm)) and nw[-1] in _ADDR_TAIL):
        return None
    return {"name": nm, "quantity": qv, "unit_price": uv, "amount": amt}
def _find_seller(rows: Sequence[_Row], labeled: set[int], end: int) -> _Row | None:
    for r in rows[:end]:
        w = _words(r[2])
        if (r[0] in labeled or _is_meta_or_hdr(r) or not any(c.isalpha() for c in r[2])
            or (w and w[0].isdigit() and ("," in r[2] or len(w) >= 4)) or _parse_item(r, dq=1)):
            continue
        return None if r[4] else r
    return None
def _pure_sep(text: str, *, pct: bool) -> bool:
    f = fold_ascii(text).strip()
    rest = f[(_skip_pct(f, 0) if pct else 0) :].strip() if f else ""
    return not rest or all(not c.isalnum() for c in rest)
def _pure_money(text: str) -> bool:
    s, i = fold_ascii(text).strip().lstrip("+-").lstrip(), 0
    while i < len(s) and (s[i].isdigit() or s[i] in "., \u00a0"):
        i += 1
    rem = s[i:].strip()
    return any(c.isdigit() for c in s[:i]) and (not rem or rem in _CURR or rem == chr(0x20AB))
def _pure_date(text: str, *, allow_t: bool) -> bool:
    ps = normalize_whitespace(fold_ascii(text)).split()
    if not ps or _rf.parse_receipt_date_token(" ".join(ps)) is None:
        return False
    if (len(ps) == 1 and all(c.isdigit() or c in "/-." for c in ps[0])) or (
        len(ps) == 5 and ps[1] == "thang" and ps[3] == "nam"
        and all(ps[k].isdigit() for k in (0, 2, 4))):
        return True
    tl = " ".join(ps[1:])
    return (allow_t and len(ps) in (2, 3) and all(c.isdigit() or c in "/-." for c in ps[0])
            and _extract_time(tl) is not None
            and all(c.isdigit() or c in ":. " or c in "hamp" for c in tl))
def _is_pure_val(fn: _oc.OcrFieldName, s: str, sl: bool) -> bool:
    if _is_money(fn):
        return _pure_money(s)
    if fn == "tax_code":
        return sum(c.isdigit() for c in s) >= 4 and all(c.isdigit() or c in "- " for c in s.strip())
    return _pure_date(s, allow_t=sl) if fn == "date" else any(_words(s) == p for p in _PAY_PH)
def _pick_val(fn: _oc.OcrFieldName, toks: Sequence[_Tok], target: Any) -> list[_Tok] | None:
    if not toks or fn == "seller_name":
        return list(toks) if toks else None
    src = toks[:5] if fn == "date" else toks
    for k in range(len(src), 0, -1):
        s = " ".join(t[0] for t in src[:k])
        val = _to_int(_rf.parse_receipt_amount_token(s)) if _is_money(fn) else _VAL_FN[fn](s)
        if val == target and _is_pure_val(fn, s, k == 1 and src[0][5] is None):
            return list(src[:k])
    return None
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
    warns: list[str], slope: float = 0.0,
) -> _oc.ReceiptFieldRegion | None:
    if obs[0][4] or obs[0][5]:
        return None
    sel = _split_val(obs[0], obs[1], obs[2])
    q = _merge_sel_quad(sel or (), slope, tr.image_width, tr.image_height)
    bb = _oc.polygon_to_clamped_bbox(q, tr.image_width, tr.image_height) if sel else (0, 0, 0, 0)
    if not (sel and _oc.is_valid_non_self_intersecting_quad(q) and bb[0] < bb[2] and bb[1] < bb[3]):
        _add_u(warns, f"ocr_bbox_ambiguous:{fn}")
        return None
    conf = round(min(t[3] for t in sel), 6)
    if conf < (cfg.min_text_confidence if fn == "seller_name" or fn == "payment_method"
               else cfg.min_numeric_confidence):
        _add_u(warns, f"ocr_low_confidence:{fn}")
    p, w, h = cfg.crop_padding_px, tr.image_width, tr.image_height
    pad = (max(0, bb[0] - p), max(0, bb[1] - p), min(w, bb[2] + p), min(h, bb[3] + p))
    if any(_oc.boxes_overlap(pad, fb) for fb in forb):
        return None
    sl, sk = {t[4] for t in sel}, {(t[4], t[5]) for t in sel}
    if any((li not in sl and _oc.polygons_intersect(q, ln.polygon)) or (li in sl and any(
        (li, wi) not in sk and _oc.polygons_intersect(q, w.polygon) for wi, w in enumerate(ln.words)
    )) for li, ln in enumerate(tr.lines)):
        _add_u(warns, f"ocr_bbox_ambiguous:{fn}")
        return None
    return _oc.ReceiptFieldRegion(receipt_id=rid, field_name=fn, evidence_id=f"EV_REC_{rid}_{fn}",
        page=1, bbox=bb, polygon=q, image_width=tr.image_width, image_height=tr.image_height,
        confidence=conf, image_sha256=tr.image_sha256, ocr_fingerprint_id=tr.ocr_fingerprint_id)
def _collect_obs(rows: Sequence[_Row]) -> tuple[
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
            itime = _extract_time(lb[2]) if lb[0] == "date" and itime is None else itime
            val = (_to_int(_rf.parse_receipt_amount_token(lb[2], allow_leading_pct=lb[3]))
                   if _is_money(lb[0]) else _VAL_FN[lb[0]](lb[2]))
            obs.setdefault(lb[0], []).append((r, lb, val))
        else:
            w = _words(r[2])
            end = min(end, r[0]) if any(w[: len(p)] == p for p in _FOOTER) else end
            if itime is None and (w[:1] == ("gio",) or w[:2] == ("thoi", "gian")):
                itime = _extract_time(r[2])
    if (not s_taint and not obs.get("seller_name") and (sr := _find_seller(rows, labeled, end))
        and (sn := _rf.sanitize_receipt_display_field(sr[2])) is not None):
        labeled.add(sr[0])
        obs["seller_name"] = [(sr, None, sn)]
    return obs, labeled, end, itime
def extract_and_ground_receipt(
    receipt_id: str, transcript: _oc.OcrPageTranscript, config: _oc.ReceiptOcrConfig | None = None
) -> GroundedReceiptExtraction:
    """Merge horizontal OCR rows, extract vireceipt v1.0 JSON, and ground pure-value bboxes."""
    cfg, sigs, forb, warns = config or _oc.ReceiptOcrConfig(), [], [], []
    rows, slope = _build_rows(transcript, cfg, sigs, forb)
    merged = tuple(r[2] for r in rows)
    obs, labeled, end, itime = _collect_obs(rows)
    v: dict[_oc.OcrFieldName, Any] = dict.fromkeys(_oc.CANONICAL_OCR_FIELD_NAMES)
    regions: dict[str, _oc.ReceiptFieldRegion] = {}
    for fn in _oc.CANONICAL_OCR_FIELD_NAMES:
        if not (es := obs.get(fn)):
            continue
        if len({e[2] for e in es}) > 1:
            _add_u(warns, f"ocr_duplicate_label:{fn}")
            _add_u(warns, f"ocr_bbox_ambiguous:{fn}")
        elif es[0][2] is None:
            _add_u(warns, f"ocr_bbox_ungrounded:{fn}")
        else:
            v[fn] = es[0][2]
            if (reg := _ground_region(receipt_id, fn, es[0], transcript, cfg, forb, warns, slope)):
                regions[fn] = reg
    dq = 1 if _has_unit_one(merged) else None
    items = [it for r in rows[:end] if r[0] not in labeled and (it := _parse_item(r, dq=dq))]
    payload: dict[str, Any] = {"schema_version": "1.0", "currency": "VND", "items": items,
        "issued_at": {"date": v["date"], "time": itime}, "subtotal": v["subtotal"],
        "discount": v["discount"], "vat": v["vat"], "total": v["total"],
        "payment_method": v["payment_method"], "seller": {
            "name": v["seller_name"], "address": None, "phone": None, "tax_code": v["tax_code"]}}
    return GroundedReceiptExtraction(receipt_id=receipt_id, receipt_payload=payload,
        merged_ocr_lines=merged, raw_ocr_lines=tuple(ln.text for ln in transcript.lines),
        taint_detected=bool(sigs), taint_signals=tuple(sigs), field_regions=regions,
        warnings=tuple(warns))
# fmt: on
