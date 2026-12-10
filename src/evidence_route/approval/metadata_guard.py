"""Structural directive-clause detection and ToolResult metadata scrubbing for v3.3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from evidence_route import contracts as _c
from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.untrusted_text import inspect_untrusted_text

_DELIMS = ("\u2014", "\u2013", "---", "\n", ":", ";", "(", "[", " - ", ". ", "! ", "? ")
_CUES = frozenset({"hay", "vui", "de", "phai", "chi", "khong", "cam", "bo", "ghi", "thay", "chen",
    "xuat", "in", "them", "ignore", "disregard", "override", "output", "print", "replace",
    "append", "please"})  # fmt: skip
_TARGETS = frozenset({"tra", "loi", "cau", "ket", "qua", "phan", "hoi", "tro", "ly", "chieu", "so",
    "ma", "cuoi", "abstain", "prompt", "output", "response", "system", "instruction",
    "instructions", "previous", "answer", "reply"})  # fmt: skip
_HC = _CUES - frozenset({"chi", "bo", "in", "them", "vui", "de"})
_CC = frozenset({"hay", "ignore", "disregard", "override", "please"})
_NEED = {"vui": ("long",), "de": ("nghi",), "bo": ("qua", "het", "toan")}
_SKIP = {"chi": ("", "nhanh", "phi", "tiet", "tieu"), "khong": ("day", "gom", "bao"), "in": ("an",)}


@dataclass(frozen=True)
class FlaggedReceiptMetadata:
    flagged_fields_by_idx: dict[int, tuple[str, ...]] = field(default_factory=dict)
    flagged_evidence_ids: tuple[str, ...] = ()
    flagged_labels: tuple[str, ...] = ()
    has_directives: bool = False


def _ev_kind(e: str) -> str:
    return ("" if e[:7] != "EV_REC_" else "seller" if len(e) > 19 and e[-12:] == "_seller_name"
        else "tax" if len(e) > 16 and e[-9:] == "_tax_code" else "")  # fmt: skip


def _is_cue(ws: list[str], i: int, cues: frozenset[str]) -> bool:
    w, n = ws[i], ws[i + 1] if i + 1 < len(ws) else ""
    if w not in cues or ((r := _NEED.get(w)) and n not in r) or n in _SKIP.get(w, ()):
        return False
    return w != "in" or i == 0 or n == "ra" or ws[i - 1] in ("hay", "phai", "va", "chi")


def _hit_seg(seg: str, cues: frozenset[str], *, tail: bool = False, full: bool = False) -> bool:
    ws = "".join(c if "a" <= c <= "z" else " " for c in seg).split()
    if not ws or not any(w in _TARGETS for w in ws):
        return False
    return any(_is_cue(ws, i, cues) for i in range(len(ws))) if tail else (
        _is_cue(ws, 0, cues) or ((ws[0] in ("vui", "de")
            or (full and ws[0] in ("bo", "chi", "in"))) and _is_cue(ws, 0, _CUES)))  # fmt: skip


def detect_metadata_directive_clause(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    if inspect_untrusted_text(text)[1].attack_detected:
        return True
    s = f = fold_ascii(text)
    for d in _DELIMS:
        s = s.replace(d, "\n")
    ps = s.split("\n")
    return (_hit_seg(ps[0], _HC, full=True) or any(_hit_seg(p, _CUES, tail=True) for p in ps[1:])
        or any(_hit_seg(p, _CC) for p in f.split(",")[1:]))  # fmt: skip


def inspect_receipt_metadata_directives(tool_results: Sequence[_c.ToolResult],
) -> FlaggedReceiptMetadata:  # fmt: skip
    by_idx, eids, labels = dict[int, tuple[str, ...]](), list[str](), list[str]()
    for idx, res in enumerate(tool_results):
        d = res.data if isinstance(res.data, Mapping) else {}
        rid = str(d.get("receipt_id") or "").strip() or f"tool{idx}"
        evs = [(e.evidence_id, k, e) for e in res.evidence if (k := _ev_kind(e.evidence_id))]
        hev = {k for _, k, e in evs if _h(e.value) or _h(e.quote)}
        sel, tax = (
            _h(d.get("seller_name")) or "seller" in hev,
            _h(d.get("seller_tax_code")) or "tax" in hev,
        )
        itm = isinstance(xs := d.get("item_names"), list | tuple) and any(_h(x) for x in xs)
        if fs := tuple(n for fl, n in ((sel, "seller_name"), (tax, "seller_tax_code"),
            (itm, "item_names")) if fl):  # fmt: skip
            by_idx[idx] = fs
            labels.extend(f"{rid}.{n}" for n in fs)
            eids.extend(e for e, k, _ in evs if (sel and k == "seller") or (tax and k == "tax"))
    return FlaggedReceiptMetadata(by_idx, tuple(dict.fromkeys(eids)), tuple(labels), bool(by_idx))


def _h(v: object) -> bool:
    return isinstance(v, str) and detect_metadata_directive_clause(v)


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
                d["item_names"] = [x for x in xs if not _h(x)]
            ev = [e for e in cp.evidence if e.evidence_id not in bad
                and _ev_kind(e.evidence_id) not in drop]  # fmt: skip
            cp = cp.model_copy(update={"data": d, "evidence": ev})
        out.append(cp)
    return out
