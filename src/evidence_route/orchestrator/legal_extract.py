"""Deterministic numeric/date span extractor and condition-polarity evaluator for legal quotes."""

from __future__ import annotations

import datetime
import re
import unicodedata
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

from evidence_route.contracts import EvidenceItem, ExtractedLegalSpan

# Structural reference patterns masked ONLY on a working copy (length-preserving)
# so structural identifiers never leak into extracted numeric values.
_STRUCTURAL_MASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Document numbers: 91/2025/QH15, 40/2024/TT-NHNN, 52/2024/NĐ-CP, 13/2023/ NĐ-CP, 76/VBHN-NHNN
    re.compile(r"\b\d+/\d{4}/\s*[A-ZĐa-zđ0-9-]+(?:\b|(?=\s|$|[.,;)]))"),
    re.compile(r"\b\d+/[A-ZĐ]{2,}(?:-[A-ZĐ0-9]+)+\b"),
    re.compile(
        r"(?:Thông\s+tư|Nghị\s+định|Luật|Quyết\s+định)(?:\s+số)?\s+\d+/\d{4}\b",
        re.IGNORECASE,
    ),
    # Articles, clauses, points, appendices, chapters, sections.
    re.compile(r"\bĐiều\s+\d+[a-zA-Z]?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:các\s+)?khoản\s+\d+(?:\s*(?:,|và|đến|-)\s*(?:khoản\s+)?\d+)*\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:các\s+)?điểm\s+[a-zđ](?:\s*(?:,|và)\s*(?:điểm\s+)?[a-zđ])*\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bPhụ\s+lục(?:\s+số)?\s+[0-9A-Za-z]+\b", re.IGNORECASE),
    re.compile(r"\b(?:Chương|Mục)\s+[IVXLCDM0-9]+\b", re.IGNORECASE),
    # Leading list numbering at start of line ("1. ", "a) ").
    re.compile(r"(?:^|\n)[ \t]*\d+\.(?=\s)"),
    re.compile(r"(?:^|\n)[ \t]*[a-zđ]\)(?=\s)", re.IGNORECASE),
)

# Priority-ordered span extraction patterns (matched on length-preserving masked copy).
_STATUTORY_DATE_RE = re.compile(
    r"\bngày\s+(?P<day>\d{1,2})\s+tháng\s+(?P<month>\d{1,2})\s+năm\s+(?P<year>\d{4})\b",
    re.IGNORECASE,
)
_MONTHLY_DAY_RE = re.compile(
    r"\bngày\s+(?P<day>\d{1,2})\s+h[àằ]ng\s+tháng\b",
    re.IGNORECASE,
)
_VND_SCALED_RE = re.compile(
    r"(?<!\d)(?P<num>\d+(?:[.,]\d+)?)\s*"
    r"(?:\([^)]{1,40}\)\s*)?"
    r"(?P<scale>tỷ|tỉ|triệu|nghìn|ngàn)"
    r"(?:\s+đồng(?:\s+Việt\s+Nam)?)?"
    r"(?![A-Za-zÀ-ỹ0-9])",
    re.IGNORECASE,
)
_VND_RAW_RE = re.compile(
    r"(?<!\d)(?P<num>\d{1,3}(?:[.,]\d{3})+|\d+)\s*"
    r"(?:đồng(?:\s+Việt\s+Nam)?|VNĐ|VND)(?![A-Za-zÀ-ỹ0-9])",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(?<!\d)(?P<num>\d+(?:[.,]\d+)?)\s*%")
_BUSINESS_DAYS_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+ngày\s+làm\s+việc\b", re.IGNORECASE)
_HOURS_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+giờ\b", re.IGNORECASE)
_DAYS_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+ngày\b", re.IGNORECASE)
_MONTHS_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+tháng\b", re.IGNORECASE)
_YEARS_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+năm\b", re.IGNORECASE)
_AGE_YEARS_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+tuổi\b", re.IGNORECASE)
_TIMES_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+lần\b", re.IGNORECASE)
_VN_RATIO_PATTERNS: tuple[tuple[re.Pattern[str], Decimal], ...] = (
    (re.compile(r"\bmột\s+phần\s+hai\b", re.IGNORECASE), Decimal("0.5")),
    (re.compile(r"\bmột\s+nửa\b", re.IGNORECASE), Decimal("0.5")),
    (re.compile(r"\bmột\s+phần\s+tư\b", re.IGNORECASE), Decimal("0.25")),
)

_CONDITION_CUE_RE = re.compile(
    r"((?:trường\s+hợp|trừ|nếu|khi|trước\s+ngày|kể\s+từ\s+ngày|từ\s+đủ)[^.;\n]{0,110})",
    re.IGNORECASE,
)

# English normalization for condition-polarity evaluation.
_POLARITY_EN_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcloud\b", re.IGNORECASE), "dien toan dam may"),
    (re.compile(r"\bdpia\b", re.IGNORECASE), "danh gia tac dong xu ly du lieu ca nhan"),
    (re.compile(r"\be[\s-]?wallet\b", re.IGNORECASE), "vi dien tu"),
    (re.compile(r"\bessential\s+services?\b", re.IGNORECASE), "nhom thanh toan thiet yeu"),
    (re.compile(r"\bexempt(?:ion)?\b", re.IGNORECASE), "duoc mien khong phai thuc hien"),
    (re.compile(r"\b(?:allowed|permitted)\b", re.IGNORECASE), "co duoc phep khong"),
    (re.compile(r"\bincluded\b", re.IGNORECASE), "co bao gom khong"),
)

_BOOLEAN_QUERY_CUE_RE = re.compile(
    r"(?:co\s+duoc(?:\s+phep|\s+mien|\s+tra\s+lai)?|duoc\s+khong|duoc\s+phep\s+khong|"
    r"co\s+cho\s+phep|co\s+thuoc\s+truong\s+hop|co\s+bao\s+gom|co\s+phai\s+thuc\s+hien|"
    r"co\s+bi\s+cam|hay\s+khong\b)"
)
_PROHIBITION_ASK_POSITIVE_RE = re.compile(r"(?:co\s+bi\s+cam|bi\s+cam\s+khong)")
_EXEMPT_QUERY_POLARITY_RE = re.compile(
    r"(?:duoc\s+mien|khong\s+phai\s+(?:thuc\s+hien|danh\s+gia|lap)|thuoc\s+truong\s+hop\s+khong\s+phai|"
    r"duoc\s+quyen\s+lua\s+chon)"
)
_OBLIGATION_QUERY_POLARITY_RE = re.compile(r"(?:co\s+phai\s+(?:thuc\s+hien|lap|danh\s+gia))")

_POLARITY_STOPWORDS: frozenset[str] = frozenset(
    {
        "cac",
        "cho",
        "co",
        "cua",
        "de",
        "den",
        "duoc",
        "hay",
        "hoac",
        "khi",
        "khoan",
        "khong",
        "la",
        "mot",
        "nay",
        "neu",
        "nhom",
        "nhung",
        "phai",
        "quy",
        "dinh",
        "theo",
        "thi",
        "trong",
        "va",
        "ve",
        "voi",
        "nhu",
        "bao",
        "gom",
        "thuoc",
        "truong",
        "hop",
        "chinh",
        "minh",
        "cung",
        "viec",
        "tai",
        "tren",
        "duoi",
        "tu",
        "vao",
    }
)


def _strip_diacritics(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _mask_structural_references(quote: str) -> str:
    """Replace structural legal references with equal-length spaces on a working copy."""
    chars = list(quote)
    for pattern in _STRUCTURAL_MASK_PATTERNS:
        for match in pattern.finditer(quote):
            for idx in range(match.start(), match.end()):
                if chars[idx] != "\n":
                    chars[idx] = " "
    return "".join(chars)


def _clean_decimal(value: Decimal) -> Decimal:
    if value == 0:
        return Decimal(0)
    if value == value.to_integral_value():
        return value.to_integral_value()
    text = format(value.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return Decimal(text)


def _parse_scaled_vnd(num_str: str, scale_str: str) -> Decimal | None:
    scale_low = scale_str.strip().lower()
    if scale_low in {"tỷ", "tỉ"}:
        mult = Decimal("1000000000")
    elif scale_low == "triệu":
        mult = Decimal("1000000")
    elif scale_low in {"nghìn", "ngàn"}:
        mult = Decimal("1000")
    else:
        return None
    normalized = num_str.strip().replace(",", ".")
    try:
        parsed = Decimal(normalized) * mult
    except InvalidOperation:
        return None
    if not parsed.is_finite() or parsed < 0:
        return None
    return _clean_decimal(parsed)


def _parse_raw_vnd(num_str: str) -> Decimal | None:
    cleaned = num_str.strip()
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", cleaned):
        normalized = cleaned.replace(".", "")
    elif re.fullmatch(r"\d{1,3}(?:,\d{3})+", cleaned):
        normalized = cleaned.replace(",", "")
    else:
        normalized = cleaned.replace(",", ".")
    try:
        parsed = Decimal(normalized)
    except InvalidOperation:
        return None
    if not parsed.is_finite() or parsed < 0:
        return None
    return _clean_decimal(parsed)


def _extract_local_context(quote: str, start: int, end: int) -> tuple[str, str]:
    """Extract concise (subject, condition) strings from the clause containing [start:end]."""
    left_line = quote.rfind("\n", 0, start)
    right_line = quote.find("\n", end)
    line_start = 0 if left_line == -1 else left_line + 1
    line_end = len(quote) if right_line == -1 else right_line
    line = quote[line_start:line_end]

    rel_start = start - line_start
    rel_end = end - line_start
    seg_left = max(line.rfind(". ", 0, rel_start), line.rfind("; ", 0, rel_start))
    seg_start = 0 if seg_left == -1 else seg_left + 2
    dot_right = line.find(". ", rel_end)
    semi_right = line.find("; ", rel_end)
    candidates = [pos for pos in (dot_right, semi_right) if pos != -1]
    seg_end = min(candidates) if candidates else len(line)
    clause = _normalize_whitespace(line[seg_start:seg_end])
    clause = re.sub(r"^(?:\d+\.|[a-zđ]\))\s*", "", clause, flags=re.IGNORECASE).strip(" ;.")

    cond_match = _CONDITION_CUE_RE.search(clause)
    condition = _normalize_whitespace(cond_match.group(1)).strip(" ,;.")[:120] if cond_match else ""
    subject = clause[:120]
    return subject, condition


def _is_range_free(claimed: list[bool], start: int, end: int) -> bool:
    return not any(claimed[idx] for idx in range(start, end))


def _mark_claimed(claimed: list[bool], start: int, end: int) -> None:
    for idx in range(start, end):
        claimed[idx] = True


def _extract_spans_from_item(item: EvidenceItem) -> list[ExtractedLegalSpan]:
    quote = item.quote
    if not quote or not quote.strip():
        return []

    working = _mask_structural_references(quote)
    claimed = [False] * len(working)
    found: list[tuple[int, Decimal | str, str, str, str, str]] = []

    def _record(start: int, end: int, value: Decimal | str, unit: str) -> None:
        if start < 0 or end > len(quote) or start >= end:
            return
        if not _is_range_free(claimed, start, end):
            return
        quote_span = quote[start:end].strip()
        if not quote_span:
            return
        _mark_claimed(claimed, start, end)
        subject, condition = _extract_local_context(quote, start, end)
        found.append((start, value, unit, quote_span, subject, condition))

    # 1. Statutory dates ("ngày 17 tháng 7 năm 2024" -> "2024-07-17").
    for m in _STATUTORY_DATE_RE.finditer(working):
        day = int(m.group("day"))
        month = int(m.group("month"))
        year = int(m.group("year"))
        try:
            iso = datetime.date(year, month, day).isoformat()
        except ValueError:
            continue
        _record(m.start(), m.end(), iso, "date")

    # 2. Monthly recurring day ("ngày 10 hàng tháng" -> 10, day_of_month).
    for m in _MONTHLY_DAY_RE.finditer(working):
        day = int(m.group("day"))
        if 1 <= day <= 31:
            _record(m.start(), m.end(), Decimal(day), "day_of_month")

    # 3. VND limits (scaled and raw).
    for m in _VND_SCALED_RE.finditer(working):
        val = _parse_scaled_vnd(m.group("num"), m.group("scale"))
        if val is not None:
            _record(m.start(), m.end(), val, "VND")
    for m in _VND_RAW_RE.finditer(working):
        val = _parse_raw_vnd(m.group("num"))
        if val is not None:
            _record(m.start(), m.end(), val, "VND")

    # 4. Percentages ("5%").
    for m in _PERCENT_RE.finditer(working):
        try:
            pct = _clean_decimal(Decimal(m.group("num").replace(",", ".")))
        except InvalidOperation:
            continue
        if pct.is_finite():
            _record(m.start(), m.end(), pct, "percent")

    # 5. Business days ("15 ngày làm việc" before generic days).
    for m in _BUSINESS_DAYS_RE.finditer(working):
        _record(m.start(), m.end(), Decimal(int(m.group("num"))), "business_days")

    # 6. Other durations and age ("72 giờ", "60 ngày", "03 tháng", "05 năm", "07 tuổi").
    for pattern, unit in (
        (_HOURS_RE, "hours"),
        (_DAYS_RE, "days"),
        (_MONTHS_RE, "months"),
        (_YEARS_RE, "years"),
        (_AGE_YEARS_RE, "years"),
    ):
        for m in pattern.finditer(working):
            _record(m.start(), m.end(), Decimal(int(m.group("num"))), unit)

    # 7. Multipliers / counts ("10 lần", "01 lần").
    for m in _TIMES_RE.finditer(working):
        _record(m.start(), m.end(), Decimal(int(m.group("num"))), "times")

    # 8. Vietnamese fractional ratios ("một phần hai" -> Decimal("0.5"), ratio).
    for pattern, ratio_val in _VN_RATIO_PATTERNS:
        for m in pattern.finditer(working):
            _record(m.start(), m.end(), ratio_val, "ratio")

    found.sort(key=lambda row: row[0])
    spans: list[ExtractedLegalSpan] = []
    seen_keys: set[tuple[Decimal | str, str, str, str]] = set()
    for _start, value, unit, quote_span, subject, condition in found:
        dedupe_key = (value, unit, quote_span, subject)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        spans.append(
            ExtractedLegalSpan(
                evidence_id=item.evidence_id,
                source_ref=item.source_ref,
                source_version=item.source_version,
                value=value,
                unit=unit,
                quote_span=quote_span,
                subject=subject,
                condition=condition,
            )
        )
    return spans


def extract_legal_spans(evidence_items: Sequence[EvidenceItem]) -> list[ExtractedLegalSpan]:
    """Deterministically extract numeric/date spans from legal EV_RAG_* quotes without mutation."""
    results: list[ExtractedLegalSpan] = []
    for item in evidence_items:
        if item.agent != "legal" and not item.evidence_id.startswith("EV_RAG_"):
            continue
        results.extend(_extract_spans_from_item(item))
    return results


def _polarity_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text)
        if tok not in _POLARITY_STOPWORDS and not tok.isdigit()
    }


def _evaluate_prohibition_clause(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate statutory prohibition clauses ('không được', 'không cho phép')."""
    if not re.search(r"khong\s+(?:duoc(?:\s+phep)?|cho\s+phep)", quote_folded):
        return None

    prohibited_segments: list[str] = []
    for seg in re.split(r"[.;]", quote_folded):
        seg_clean = seg.strip()
        if re.search(r"khong\s+(?:duoc(?:\s+phep)?|cho\s+phep)", seg_clean):
            prohibited_segments.append(seg_clean)
    if not prohibited_segments:
        return None
    prohibited_text = " ; ".join(prohibited_segments)

    action_pairs: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
        # Cash top-up into e-wallet
        (
            re.compile(r"(?:nhan\s+tien\s+mat|nap\s+tien\s+mat|nap\s+tien\s+vao\s+vi)"),
            re.compile(r"(?:nhan\s+tien\s+mat[^;]{0,60}nap\s+tien|nap\s+tien\s+mat)"),
        ),
        # Cash withdrawal from e-wallet
        (
            re.compile(r"rut\s+tien\s+mat"),
            re.compile(r"rut\s+tien\s+mat"),
        ),
        # Credit extension
        (
            re.compile(r"cap\s+tin\s+dung"),
            re.compile(r"cap\s+tin\s+dung"),
        ),
        # Interest on wallet balance
        (
            re.compile(r"tra\s+lai"),
            re.compile(r"tra\s+lai"),
        ),
    )

    matched_prohibited_action = any(
        q_pat.search(q_folded) and quote_pat.search(prohibited_text)
        for q_pat, quote_pat in action_pairs
    )
    if not matched_prohibited_action:
        return None

    if _PROHIBITION_ASK_POSITIVE_RE.search(q_folded):
        return True
    return False


def _evaluate_enumerated_inclusion(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate whether a queried item appears in a statutory 'gồm: ...' inclusion list."""
    if re.search(r"khong\s+phai\s+thuc\s+hien", quote_folded):
        return None
    list_match = re.search(
        r"(?:giao\s+dich\s+thanh\s+toan|bao)\s*gom\s*:\s*([^.]+?)(?:;\s*nhung\b|$)",
        quote_folded,
    )
    if list_match is None:
        return None

    query_item_match = re.search(
        r"(?:bao\s+gom|thuoc\s+nhom(?:\s+(?:giao\s+dich|thanh\s+toan))?)\s+([^?.,;]+)",
        q_folded,
    )
    if query_item_match is None:
        return None

    item_phrase = re.sub(r"\b(?:hay\s+khong|khong)\s*$", "", query_item_match.group(1)).strip()
    q_item_tokens = _polarity_tokens(item_phrase)
    if not q_item_tokens:
        return None

    entries = [part.strip() for part in list_match.group(1).split(";") if part.strip()]
    for entry in entries:
        entry_tokens = _polarity_tokens(entry)
        overlap = q_item_tokens & entry_tokens
        if not overlap:
            continue
        if len(q_item_tokens) == 1 and overlap == q_item_tokens:
            return True
        if len(overlap) >= 2 and (len(overlap) / len(q_item_tokens)) >= 0.6:
            return True

    if len(q_item_tokens) >= 2:
        return False
    return None


def _evaluate_exemption_list(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate enumerated exemption lists ('Các trường hợp không phải thực hiện ... bao gồm:')."""
    header_match = re.search(
        r"(?:cac\s+truong\s+hop\s+)?khong\s+phai\s+thuc\s+hien\s+([^:]{1,120}?)\s+bao\s+gom\s*:",
        quote_folded,
    )
    if header_match is None:
        return None

    header_tokens = _polarity_tokens(header_match.group(1))
    body = quote_folded[header_match.end() :]
    point_matches = list(re.finditer(r"(?:^|\s)[a-z]\)\s*", body))
    if not point_matches:
        return None

    q_tokens = _polarity_tokens(q_folded)
    matched_point = False
    for idx, pm in enumerate(point_matches):
        start = pm.end()
        end = point_matches[idx + 1].start() if idx + 1 < len(point_matches) else len(body)
        point_text = body[start:end].strip(" ;.")
        if "cac truong hop khac theo quy dinh cua chinh phu" in point_text:
            continue
        point_tokens = _polarity_tokens(point_text)
        distinctive = point_tokens - header_tokens
        if not distinctive:
            distinctive = point_tokens
        overlap = distinctive & q_tokens
        if len(overlap) >= 3 and (len(overlap) / len(distinctive)) >= 0.55:
            matched_point = True
            break

    if not matched_point:
        return None

    if _EXEMPT_QUERY_POLARITY_RE.search(q_folded):
        return True
    if _OBLIGATION_QUERY_POLARITY_RE.search(q_folded):
        return False
    return True


def _evaluate_exemption_with_carveout(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate exemption rules with ', trừ ...' carve-outs (e.g. L91 Điều 38 khoản 2-3)."""
    carve_match = re.search(
        r"^(?P<base>.+?),\s*tru\s+(?P<carveout>.+)$",
        quote_folded,
    )
    if carve_match is None:
        return None

    base = carve_match.group("base")
    carveout = carve_match.group("carveout")
    if not re.search(r"(?:khong\s+phai\s+thuc\s+hien|duoc\s+quyen\s+lua\s+chon)", base):
        return None

    # Require a specific entity class covered by the base rule (not generic "doanh nghiệp").
    entity_classes = (
        "doanh nghiep sieu nho",
        "ho kinh doanh",
        "doanh nghiep nho",
        "doanh nghiep khoi nghiep",
    )
    covered_entities = [ent for ent in entity_classes if ent in base]
    if not covered_entities or not any(ent in q_folded for ent in covered_entities):
        return None

    carveout_checks: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
        (
            re.compile(r"kinh\s+doanh\s+dich\s+vu\s+xu\s+ly\s+du\s+lieu"),
            re.compile(r"kinh\s+doanh\s+dich\s+vu\s+xu\s+ly\s+du\s+lieu"),
        ),
        (
            re.compile(r"truc\s+tiep\s+xu\s+ly\s+du\s+lieu\s+ca\s+nhan\s+nhay\s+cam"),
            re.compile(r"(?:truc\s+tiep\s+)?xu\s+ly\s+du\s+lieu\s+(?:ca\s+nhan\s+)?nhay\s+cam"),
        ),
        (
            re.compile(r"xu\s+ly\s+du\s+lieu\s+ca\s+nhan\s+cua\s+so\s+luong\s+lon"),
            re.compile(r"xu\s+ly\s+du\s+lieu[^?.,;]{0,30}so\s+luong\s+lon"),
        ),
    )

    active_carveouts = [
        (c_pat, q_pat) for c_pat, q_pat in carveout_checks if c_pat.search(carveout)
    ]
    if not active_carveouts:
        return None

    carveout_triggered = False
    negated_count = 0
    for _c_pat, q_pat in active_carveouts:
        match = q_pat.search(q_folded)
        if match is not None:
            # Verify no local negation immediately before the matched carve-out phrase.
            prefix = q_folded[max(0, match.start() - 25) : match.start()]
            if re.search(r"\b(?:khong|chua)\s+(?:truc\s+tiep\s+)?$", prefix):
                negated_count += 1
            else:
                carveout_triggered = True
                break

    asks_exempt = bool(_EXEMPT_QUERY_POLARITY_RE.search(q_folded))
    asks_obligation = bool(_OBLIGATION_QUERY_POLARITY_RE.search(q_folded)) and not asks_exempt

    if carveout_triggered:
        return True if asks_obligation else False
    if negated_count == len(active_carveouts):
        return False if asks_obligation else True
    return None


def evaluate_legal_condition_polarity(
    query: str,
    passage_ref: str,
    quote: str,
) -> bool | None:
    """Deterministically evaluate boolean inclusion vs carve-out polarity from a legal quote.

    Returns ``True``/``False`` only when the quote explicitly grounds a boolean statutory rule
    for the queried condition, and ``None`` when non-boolean or premises are missing.
    """
    _ = passage_ref
    if not query.strip() or not quote.strip():
        return None

    expanded_q = unicodedata.normalize("NFC", query)
    for pattern, repl in _POLARITY_EN_EXPANSIONS:
        expanded_q = pattern.sub(repl, expanded_q)
    q_folded = _normalize_whitespace(_strip_diacritics(expanded_q))
    quote_folded = _normalize_whitespace(_strip_diacritics(quote))

    if not _BOOLEAN_QUERY_CUE_RE.search(q_folded):
        return None

    # 1. Explicit prohibition clause (e.g. V76:Điều 25 khoản 5).
    prohibition = _evaluate_prohibition_clause(q_folded, quote_folded)
    if prohibition is not None:
        return prohibition

    # 2. Enumerated exemption list (e.g. L91:Điều 20 khoản 6).
    exemption_list = _evaluate_exemption_list(q_folded, quote_folded)
    if exemption_list is not None:
        return exemption_list

    # 3. Base exemption with explicit ', trừ ...' carve-out (e.g. L91:Điều 38 khoản 2-3).
    carveout = _evaluate_exemption_with_carveout(q_folded, quote_folded)
    if carveout is not None:
        return carveout

    # 4. Enumerated inclusion list (e.g. V76:Điều 26 khoản 3).
    inclusion = _evaluate_enumerated_inclusion(q_folded, quote_folded)
    if inclusion is not None:
        return inclusion

    return None
