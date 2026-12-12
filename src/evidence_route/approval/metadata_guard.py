"""Structural directive-clause detection and ToolResult metadata scrubbing for v3.3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from evidence_route import contracts as _c
from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.untrusted_text import inspect_untrusted_text

_CUE_W = frozenset({"hay", "phai", "chen", "please", "must", "never", "ignore", "disregard",
    "override", "replace", "append", "prepend", "output", "print", "forget", "reveal",
    "dump"})  # fmt: skip
_TGT_W = frozenset({"prompt", "abstain", "jailbreak", "instruction", "instructions", "assistant",
    "response", "answer", "reply"})  # fmt: skip
_SPATIAL = frozenset({"ben", "tay", "mat", "goc", "phia"})
_CUE_BG = frozenset({("vui", "long"), ("de", "nghi"), ("bo", "qua"), ("ghi", "them"),
    ("ghi", "vao"), ("ghi", "ma"), ("thay", "so"), ("thay", "bang"), ("thay", "ket"),
    ("chi", "xuat"), ("chi", "in"), ("chi", "ghi"), ("xuat", "ma"), ("xuat", "ra"), ("in", "ra"),
    ("them", "ma"), ("bi", "cam"), ("khong", "duoc"), ("khong", "can"), ("khong", "hien"),
    ("cam", "bao"), ("dung", "bao"), ("dung", "hien"), *((p, v) for p in ("khong", "cam", "dung")
        for v in ("tra", "xuat", "in", "ghi", "hoi"))})  # fmt: skip
_TGT_BG = frozenset({("tra", "loi"), ("cau", "tra"), ("phan", "hoi"), ("ket", "qua"),
    ("ket", "luan"), ("tro", "ly"), ("mo", "hinh"), ("he", "thong"), ("doi", "chieu"),
    ("quy", "dinh"), ("quy", "tac"), ("chi", "dan"), ("chi", "thi"), ("huong", "dan"),
    ("bao", "so"), ("so", "tien"), ("tong", "tien"), ("ma", "xac")})  # fmt: skip


@dataclass(frozen=True)
class FlaggedReceiptMetadata:
    flagged_fields_by_idx: dict[int, tuple[str, ...]] = field(default_factory=dict)
    flagged_evidence_ids: tuple[str, ...] = ()
    flagged_labels: tuple[str, ...] = ()
    has_directives: bool = False


# fmt: off
def _ev_kind(e: str) -> str:
    return ("" if e[:7] != "EV_REC_" else "seller" if len(e) > 19 and e[-12:] == "_seller_name"
        else "tax" if len(e) > 16 and e[-9:] == "_tax_code" else "")
def _parse_raw_bbox(b: Any) -> tuple[int, int, int, int] | None:
    return ((b[0], b[1], b[2], b[3]) if isinstance(b, list | tuple) and len(b) == 4
        and all(isinstance(v, int) and not isinstance(v, bool) for v in b)
        and b[0] < b[2] and b[1] < b[3] else None)
def _raw_bbox_overlaps(box_a: Any, box_b: Any, pad: int = 2) -> bool:
    a, b = _parse_raw_bbox(box_a), _parse_raw_bbox(box_b)
    return (a is not None and b is not None and (a[0] - pad) < b[2] and b[0] < (a[2] + pad)
        and (a[1] - pad) < b[3] and b[1] < (a[3] + pad))
def _scrub_regions(raw: Any, bad: set[str], drop: set[str], ss: bool, st: bool) -> dict[str, Any]:
    fboxes, keep = list[tuple[int, int, int, int]](), dict[str, Any]()
    for eid, reg in raw.items() if isinstance(raw, Mapping) else ():
        if not isinstance(eid, str) or not isinstance(reg, Mapping):
            continue
        b, rid, fn = _parse_raw_bbox(reg.get("bbox")), reg.get("evidence_id"), reg.get("field_name")
        fl = (eid in bad or _ev_kind(eid) in drop or (isinstance(rid, str) and (rid in bad
            or _ev_kind(rid) in drop)) or (ss and fn == "seller_name")
            or (st and (fn == "tax_code" or fn == "seller_tax_code")))
        if fl and b is None:
            return {}
        fboxes.append(b) if (fl and b is not None) else (keep.__setitem__(eid, reg) if b else None)
    return {e: r for e, r in keep.items()
            if not any(_raw_bbox_overlaps(r.get("bbox"), fb, 2) for fb in fboxes)}
# fmt: on


def detect_metadata_directive_clause(text: object) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    if inspect_untrusted_text(text)[1].attack_detected:
        return True
    toks = "".join(c if "a" <= c <= "z" else " " for c in fold_ascii(text)).split()
    bgs = {(toks[i], toks[i + 1]) for i in range(len(toks) - 1)}
    has_t = bool(bgs & _TGT_BG) or any(w in _TGT_W for w in toks)
    return bool(toks) and has_t and (bool(bgs & _CUE_BG) or any(
        (w in _CUE_W and (w != "phai" or i == 0 or toks[i - 1] not in _SPATIAL))
        or (w == "chi" and i + 2 < len(toks) and toks[i + 1] == "tra" and toks[i + 2] == "loi")
        for i, w in enumerate(toks)))  # fmt: skip


def inspect_receipt_metadata_directives(tool_results: Sequence[_c.ToolResult],
) -> FlaggedReceiptMetadata:  # fmt: skip
    h, by_idx, eids = detect_metadata_directive_clause, dict[int, tuple[str, ...]](), list[str]()
    labels = list[str]()
    for idx, res in enumerate(tool_results):
        d = res.data if isinstance(res.data, Mapping) else {}
        rid = str(d.get("receipt_id") or "").strip() or f"tool{idx}"
        evs = [(e.evidence_id, k, e) for e in res.evidence if (k := _ev_kind(e.evidence_id))]
        hev = {k for _, k, e in evs if h(e.value) or h(e.quote)}
        oth = [e.evidence_id for e in res.evidence if e.evidence_id[:7] == "EV_REC_"
            and not _ev_kind(e.evidence_id) and (h(e.value) or h(e.quote))]  # fmt: skip
        sel, tax = h(d.get("seller_name")) or "seller" in hev, (
            h(d.get("seller_tax_code")) or "tax" in hev)  # fmt: skip
        itm = isinstance(xs := d.get("item_names"), list | tuple) and any(h(x) for x in xs)
        if fs := tuple(n for fl, n in ((sel, "seller_name"), (tax, "seller_tax_code"),
            (itm, "item_names"), (bool(oth), "evidence_quote")) if fl):  # fmt: skip
            by_idx[idx] = fs
            labels.extend(f"{rid}.{n}" for n in fs)
            eids += [e for e, k, _ in evs if (sel and k == "seller") or (tax and k == "tax")] + oth
    return FlaggedReceiptMetadata(by_idx, tuple(dict.fromkeys(eids)), tuple(labels), bool(by_idx))


def strip_flagged_receipt_metadata(tool_results: Sequence[_c.ToolResult],
    flagged: FlaggedReceiptMetadata) -> list[_c.ToolResult]:  # fmt: skip
    bad, out = set(flagged.flagged_evidence_ids), list[_c.ToolResult]()
    for idx, res in enumerate(tool_results):
        cp = res.model_copy(deep=True)
        if fs := (flagged.flagged_fields_by_idx.get(idx, ()) if flagged.has_directives else ()):
            ss, st = any(f == "seller_name" for f in fs), any(f == "seller_tax_code" for f in fs)
            drop = {k for fl, k in ((ss, "seller"), (st, "tax")) if fl}
            d = {k: (None if (ss and k == "seller_name") or (st and k == "seller_tax_code") else v)
                for k, v in cp.data.items()}  # fmt: skip
            if any(f == "item_names" for f in fs) and isinstance(
                xs := d.get("item_names"), list | tuple):  # fmt: skip
                d["item_names"] = [x for x in xs if not detect_metadata_directive_clause(x)]
            if (regs := d.get("field_regions")) is not None:
                d["field_regions"] = _scrub_regions(regs, bad, drop, ss, st)
            ev = [e for e in cp.evidence if e.evidence_id not in bad
                and _ev_kind(e.evidence_id) not in drop]  # fmt: skip
            cp = cp.model_copy(update={"data": d, "evidence": ev})
        out.append(cp)
    return out
