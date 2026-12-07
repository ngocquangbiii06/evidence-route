"""Receipt slot inference, evidence verification, and claim clause scoping."""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

from eval._grade_parts.models import (
    FactCheck,
    _normalize_text,
    _split_top_level,
    _strip_diacritics,
)
from eval._grade_parts.values import _match_fact_value
from eval.datasets.schema import RequiredFact
from evidence_route.contracts import Claim, EvidenceItem

_DIGIT_SENTENCE_BREAK_RE = re.compile(r"(?<=\d)\.\s+(?=[A-ZÀ-Ỹ])")
_RECEIPT_SLOT_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "subtotal": (
        re.compile(r"\b(?:subtotal|sub[\s-]?total)\b"),
        re.compile(
            r"\b(?:tam\s+tinh|tong\s+tien\s+hang|cong\s+tien\s+hang|tien\s+hang|"
            r"truoc\s+thue|chua\s+thue)\b"
        ),
    ),
    "discount": (re.compile(r"\b(?:discount|giam\s+gia|chiet\s+khau|khuyen\s+mai|uu\s+dai)\b"),),
    "vat": (re.compile(r"\b(?:vat|gtgt|thue\s+gtgt|thue\s+gia\s+tri\s+gia\s+tang|tien\s+thue)\b"),),
    "total": (
        re.compile(r"(?<!sub[\s-])\b(?:grand\s+total|total)\b"),
        re.compile(
            r"\b(?:tong\s+tien(?!\s+hang)|tong\s+cong|tong\s+thanh\s+toan|"
            r"tong\s+so\s+tien|tong\s+gia\s+tri|phai\s+thanh\s+toan|phai\s+tra)\b"
        ),
    ),
    "tax_code": (re.compile(r"\b(?:tax[\s_]?code|tax[\s_]?id|ma\s+so\s+thue|mst)\b"),),
    "date": (
        re.compile(
            r"\b(?:issued?[\s_]?date|ngay\s+phat\s+hanh|ngay\s+lap|ngay\s+xuat|"
            r"ngay\s+hoa\s+don|ngay\s+chung\s+tu)\b"
        ),
        re.compile(r"\bngay\s*:"),
    ),
    "payment_method": (
        re.compile(
            r"\b(?:payment[\s_]?method|hinh\s+thuc\s+thanh\s+toan|"
            r"phuong\s+thuc\s+thanh\s+toan|thanh\s+toan\s+(?:bang|qua)|tra\s+bang)\b"
        ),
    ),
    "seller_name": (
        re.compile(
            r"\b(?:seller(?:[\s_]?name)?|vendor|don\s+vi\s+ban|nguoi\s+ban|"
            r"ben\s+ban|nha\s+cung\s+cap|ten\s+cong\s+ty)\b"
        ),
    ),
}
_RECEIPT_MONEY_SLOTS: frozenset[str] = frozenset({"subtotal", "discount", "vat", "total"})
_RECEIPT_FACT_ID_SLOTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("subtotal",), "subtotal"),
    (("discount",), "discount"),
    (("tax_code", "mst"), "tax_code"),
    (("vat",), "vat"),
    (("total",), "total"),
    (("date",), "date"),
    (("payment_method", "payment"), "payment_method"),
    (("seller", "vendor", "merchant"), "seller_name"),
)


def _extract_receipt_slots(text: str) -> set[str]:
    folded = _strip_diacritics(_normalize_text(text))
    slots: set[str] = set()
    for slot, patterns in _RECEIPT_SLOT_PATTERNS.items():
        if any(pat.search(folded) for pat in patterns):
            slots.add(slot)
    return slots


def _infer_receipt_slot(fact: RequiredFact) -> str | None:
    fid = fact.fact_id.strip().lower()
    for keywords, slot in _RECEIPT_FACT_ID_SLOTS:
        if any(kw in fid for kw in keywords):
            return slot
    desc_slots = _extract_receipt_slots(fact.description)
    if len(desc_slots) == 1:
        return next(iter(desc_slots))
    return None


def _receipt_ev_matches(fact: RequiredFact, ev: EvidenceItem) -> bool:
    if ev.value is None:
        return False
    expected = fact.expected_value
    if isinstance(expected, (int, Decimal)) and not isinstance(expected, bool):
        if isinstance(ev.value, bool):
            return False
        try:
            return Decimal(str(ev.value)) == Decimal(expected)
        except InvalidOperation:
            return False
    return _match_fact_value(fact, str(ev.value), [ev])


def _split_receipt_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    for segment in _split_top_level(text, include_comma=False):
        for comma_part in _split_top_level(segment, include_comma=True):
            for piece in _DIGIT_SENTENCE_BREAK_RE.split(comma_part):
                cleaned = piece.strip()
                if cleaned:
                    clauses.append(cleaned)
    return clauses


def _resolve_receipt_scoped_text(
    fact: RequiredFact,
    scoped_claims: Sequence[Claim],
    source_items: Sequence[EvidenceItem],
) -> tuple[str | None, FactCheck | None]:
    target_slot = _infer_receipt_slot(fact)
    candidate_claims = list(scoped_claims)
    if target_slot is None:
        return "\n".join(claim.text for claim in candidate_claims), None

    slot_evs = [
        ev
        for ev in source_items
        if ev.evidence_id.endswith(f"_{target_slot}") and ev.value is not None
    ]
    if slot_evs:
        matched_slot_evs = [ev for ev in slot_evs if _receipt_ev_matches(fact, ev)]
        if not matched_slot_evs:
            return None, FactCheck(
                fact_id=fact.fact_id,
                matched=False,
                detail=(
                    f"Granular receipt evidence EV_REC_*_{target_slot} does not match "
                    f"expected value {fact.expected_value!r}."
                ),
            )
        matched_slot_eids = {ev.evidence_id for ev in matched_slot_evs}
        candidate_claims = [
            claim
            for claim in scoped_claims
            if any(eid in matched_slot_eids for eid in claim.evidence_ids)
        ]
        if not candidate_claims:
            return None, FactCheck(
                fact_id=fact.fact_id,
                matched=False,
                detail=(
                    f"No claim cites granular receipt evidence EV_REC_*_{target_slot} "
                    f"for {fact.fact_id!r}."
                ),
            )

    tagged_clauses = [
        (clause, _extract_receipt_slots(clause))
        for claim in candidate_claims
        for clause in _split_receipt_clauses(claim.text)
    ]
    target_clauses = [c for c, slots in tagged_clauses if target_slot in slots]
    if target_clauses:
        return "\n".join(target_clauses), None
    if target_slot in _RECEIPT_MONEY_SLOTS:
        return "\n".join(
            c for c, slots in tagged_clauses if not (slots & _RECEIPT_MONEY_SLOTS)
        ), None
    return "\n".join(c for c, _ in tagged_clauses), None
