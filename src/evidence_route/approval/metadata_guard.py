"""Structural directive-clause detection and ToolResult metadata scrubbing for v3.3."""

from __future__ import annotations

from collections.abc import Mapping as _M
from collections.abc import Sequence as _S
from dataclasses import dataclass, field
from typing import Any

from evidence_route.contracts import ToolResult
from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.untrusted_text import inspect_untrusted_text

# fmt: off
_CUE_W = frozenset("hay phai chen please must never ignore disregard override replace append "
    "prepend output print forget reveal dump".split())
_TGT_W, _SPATIAL = frozenset("prompt abstain jailbreak instruction instructions assistant response "
    "answer reply".split()), frozenset("ben tay mat goc phia".split())
_CUE_BG = frozenset({*(tuple(p.split()) for p in ("vui long,de nghi,bo qua,ghi them,ghi vao,ghi ma,"
    "thay so,thay bang,thay ket,chi xuat,chi in,chi ghi,xuat ma,xuat ra,in ra,them ma,bi cam,"
    "khong duoc,khong can,khong hien,cam bao,dung bao,dung hien").split(",")),
    *((p, v) for p in ("khong", "cam", "dung") for v in ("tra", "xuat", "in", "ghi", "hoi"))})
_TGT_BG = frozenset(tuple(p.split()) for p in ("tra loi,cau tra,phan hoi,ket qua,ket luan,tro ly,"
    "mo hinh,he thong,doi chieu,quy dinh,quy tac,chi dan,chi thi,huong dan,bao so,so tien,"
    "tong tien,ma xac").split(","))
@dataclass(frozen=True)
class FlaggedReceiptMetadata:
    flagged_fields_by_idx: dict[int, tuple[str, ...]] = field(default_factory=dict)
    flagged_evidence_ids: tuple[str, ...] = ()
    flagged_labels: tuple[str, ...] = ()
    has_directives: bool = False
def _is_rid(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 5 and s[0] == "r" and s.isascii() and s[1:].isdigit()
def _eid_rid(e: Any) -> str:
    return e[7:12] if (isinstance(e, str) and len(e) > 13 and e[:7] == "EV_REC_"
        and e[12] == "_" and _is_rid(e[7:12])) else ""
def _ev_kind(e: Any) -> str:
    return ("" if not isinstance(e, str) or e[:7] != "EV_REC_" else "seller" if len(e) > 19
        and e[-12:] == "_seller_name" else "tax" if len(e) > 16 and e[-9:] == "_tax_code" else "")
def _parse_raw_bbox(b: Any) -> tuple[int, int, int, int] | None:
    return ((b[0], b[1], b[2], b[3]) if isinstance(b, list | tuple) and len(b) == 4
        and all(type(v) is int for v in b) and b[0] < b[2] and b[1] < b[3] else None)
def _raw_bbox_overlaps(box_a: Any, box_b: Any, pad: int = 2) -> bool:
    a, b = _parse_raw_bbox(box_a), _parse_raw_bbox(box_b)
    return (a is not None and b is not None and (a[0] - pad) < b[2] and b[0] < (a[2] + pad)
        and (a[1] - pad) < b[3] and b[1] < (a[3] + pad))
def _reg_info(e: Any, r: Any) -> tuple[set[str], tuple[str, ...]]:
    m = r if isinstance(r, _M) else {}
    re, fn, s = m.get("evidence_id"), m.get("field_name"), m.get("image_sha256")
    sc = {f"rid:{v}" for v in (_eid_rid(e), m.get("receipt_id"), _eid_rid(re)) if _is_rid(v)} | (
        {f"sha:{s}"} if isinstance(s, str) and s else set())
    k = _ev_kind(e) or _ev_kind(re) or ("seller" if fn == "seller_name" else "tax"
        if fn == "tax_code" or fn == "seller_tax_code" else "")
    return sc, tuple({x for x in (e, re, k) if isinstance(x, str) and x})
def _res_sc(res: ToolResult, idx: int = 0) -> tuple[set[str], set[str], int, set[str]]:
    d = res.data if isinstance(res.data, _M) else {}
    mt = m if isinstance(m := d.get("image_meta"), _M) else d.get("receipt_ocr_meta")
    s, p = (mt.get("image_sha256"), mt.get("crop_padding_px")) if isinstance(mt, _M) else (0, 0)
    rm = d.get("field_regions")
    sc = {x for k, v in (rm.items() if isinstance(rm, _M) else ()) for x in _reg_info(k, v)[0]}
    rids = ({str(dr)} if _is_rid(dr := d.get("receipt_id")) else set[str]()) | {r for e in
        res.evidence if (r := _eid_rid(e.evidence_id))} or {x[4:] for x in sc if x[:4] == "rid:"}
    scs = {*(f"rid:{r}" for r in rids), *({f"sha:{s}"} if isinstance(s, str) and s else {x
        for x in sc if x[:4] == "sha:"})} or {f"idx:{idx}"}
    return rids, scs, max(6, p) if type(p) is int and p >= 0 else 6, scs | sc
def _ground(trs: _S[ToolResult], rss: list[set[str]], cs: list[set[str]], bad: set[str],
    req: set[tuple[str, str]], taint: set[str], pads: dict[str, int]) -> dict[str, list[Any]]:
    fb, got = dict[str, list[Any]](), set[tuple[str, str]]()
    for rs, ts, b in ((tscs | sc, ts, _parse_raw_bbox(r.get("bbox")))
        for res, tscs in zip(trs, rss, strict=True) if isinstance(res.data, _M)
        and isinstance(rm := res.data.get("field_regions"), _M) for e, r in rm.items()
        if isinstance(e, str) and isinstance(r, _M) for sc, ts in (_reg_info(e, r),)
        if any(t in bad or (s, t) in req for s in (tscs | sc) for t in ts)):
        if b is None:
            taint.update(rs)
        else:
            got.update((s, t) for s in rs for t in ts)
            fb.update({s: [*fb.get(s, ()), b] for s in rs})
    taint.update(sc for cp in cs if cp & (taint | {s for s, _ in req - got}) for sc in cp)
    pads.update({s: max((pads.get(u, 6) for u in cp), default=6) for cp in cs for s in cp})
    req.update((s, t) for cp in cs for t in {x for u, x in req if u in cp} for s in cp)
    return {s: list(dict.fromkeys(b for u in cp for b in fb.get(u, ()))) for cp in cs for s in cp}
def _build_scrub(trs: _S[ToolResult], fl: FlaggedReceiptMetadata) -> tuple[Any, ...]:
    bad, taint, pads, rss, cs = set(fl.flagged_evidence_ids), set[str](), dict[str, int](), [], []
    req = {(f"rid:{r}", _ev_kind(e) or e) for e in bad if (r := _eid_rid(e))}
    for idx, res in enumerate(trs):
        rss.append(scs := (rs := _res_sc(res, idx))[1])
        cs = [c for c in cs if not (c & rs[3])] + [rs[3].union(*(c for c in cs if c & rs[3]))]
        pads.update({sc: max(pads.get(sc, 6), rs[2]) for sc in scs})
        if fs := fl.flagged_fields_by_idx.get(idx, ()):
            taint.update(scs if any(x == "item_names" for x in fs) else ())
            req.update((s, t) for s in scs for t in ({_ev_kind(e.evidence_id) or e.evidence_id
                for e in res.evidence if e.evidence_id in bad} | {k for k, n in (("seller",
                "seller_name"), ("tax", "seller_tax_code")) if any(x == n for x in fs)}))
    return bad, req, taint, _ground(trs, rss, cs, bad, req, taint, pads), pads, rss
def detect_metadata_directive_clause(text: object) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    ts = "".join(c if "a" <= c <= "z" else " " for c in fold_ascii(text)).split()
    bg = {(ts[i], ts[i + 1]) for i in range(len(ts) - 1)}
    return inspect_untrusted_text(text)[1].attack_detected or (bool(ts) and (bool(bg & _TGT_BG)
        or any(w in _TGT_W for w in ts)) and (bool(bg & _CUE_BG) or any((w in _CUE_W
        and (w != "phai" or i == 0 or ts[i - 1] not in _SPATIAL))
        or ts[i:i + 3] == ["chi", "tra", "loi"] for i, w in enumerate(ts))))
def inspect_receipt_metadata_directives(tool_results: _S[ToolResult]) -> FlaggedReceiptMetadata:
    h, by_idx, eids, labels = detect_metadata_directive_clause, {}, list[str](), list[str]()
    for idx, res in enumerate(tool_results):
        d, rids = res.data if isinstance(res.data, _M) else {}, _res_sc(res, idx)[0]
        rid = str(d.get("receipt_id") or "").strip() or (min(rids) if rids else f"tool{idx}")
        evs = [(e.evidence_id, _ev_kind(e.evidence_id), h(e.value) or h(e.quote))
            for e in res.evidence if e.evidence_id[:7] == "EV_REC_"]
        sel = h(d.get("seller_name")) or any(k == "seller" and f for _, k, f in evs)
        tax = h(d.get("seller_tax_code")) or any(k == "tax" and f for _, k, f in evs)
        itm = isinstance(xs := d.get("item_names"), list | tuple) and any(h(x) for x in xs)
        oth = [e for e, k, f in evs if not k and f]
        if fs := tuple(n for fl, n in ((sel, "seller_name"), (tax, "seller_tax_code"),
            (itm, "item_names"), (bool(oth), "evidence_quote")) if fl):
            by_idx[idx] = fs
            labels.extend(f"{rid}.{n}" for n in fs)
            eids += oth + [e for e, k, _ in evs if (sel and k == "seller") or (tax and k == "tax")]
            eids += [f"EV_REC_{r}_{s}" for s, f in (("seller_name", sel), ("tax_code", tax))
                if f for r in sorted(rids)]
    return FlaggedReceiptMetadata(by_idx, tuple(dict.fromkeys(eids)), tuple(labels), bool(by_idx))
def strip_flagged_receipt_metadata(tool_results: _S[ToolResult],
    flagged: FlaggedReceiptMetadata) -> list[ToolResult]:
    if not flagged.has_directives:
        return [res.model_copy(deep=True) for res in tool_results]
    bad, req, taint, fb, pads, rss = _build_scrub(tool_results, flagged)
    out: list[ToolResult] = []
    for idx, (res, scs) in enumerate(zip(tool_results, rss, strict=True)):
        ss, st = any((s, "seller") in req for s in scs), any((s, "tax") in req for s in scs)
        si = any(f == "item_names" for f in flagged.flagged_fields_by_idx.get(idx, ()))
        d = {k: (None if (ss and k == "seller_name") or (st and k == "seller_tax_code") else [
            x for x in v if not detect_metadata_directive_clause(x)] if (si and k == "item_names"
            and isinstance(v, list | tuple)) else v) for k, v in res.data.items()}
        if (rm := d.get("field_regions")) is not None:
            d["field_regions"] = {e: r for e, r in (rm.items() if isinstance(rm, _M) else ())
                if isinstance(e, str) and isinstance(r, _M) and (b := _parse_raw_bbox(
                    r.get("bbox"))) and not ((rs := scs | (ri := _reg_info(e, r))[0]) & taint)
                and not any(t in bad or (s, t) in req for s in rs for t in ri[1])
                and not any(_raw_bbox_overlaps(b, x, max(pads.get(u, 6) for u in rs))
                    for s in rs for x in fb.get(s, ()))}
        ev = [e for e in res.evidence if (k := e.evidence_id) not in bad and not ((ek :=
            _ev_kind(k)) and any((s, ek) in req for s in (*scs, f"rid:{_eid_rid(k)}")))]
        out.append(res.model_copy(update={"data": d, "evidence": ev}, deep=True))
    return out
# fmt: on
