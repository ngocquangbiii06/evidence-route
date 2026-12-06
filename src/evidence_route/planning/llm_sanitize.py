"""LLM ExecutionPlan draft parsing, BI argument canonicalization, and DAG sanitization."""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from typing import Any

from evidence_route.contracts import ExecutionPlan, LLMResponse
from evidence_route.planning.models import (
    _ISO_DATE_RE,
    _VALID_BI_DIMENSIONS,
    _VALID_BI_VALUES,
    BIDimension,
)
from evidence_route.shared.json_utils import parse_llm_json_model
from evidence_route.shared.text_norm import fold_ascii

_BI_ARG_KEYS: dict[str, frozenset[str]] = {
    "aggregate_metric": frozenset({"metric_id", "start", "end", "filters"}),
    "compare_periods": frozenset(
        {"metric_id", "previous_start", "previous_end", "current_start", "current_end", "filters"}
    ),
    "breakdown_change": frozenset(
        {
            "metric_id",
            "dimension",
            "previous_start",
            "previous_end",
            "current_start",
            "current_end",
            "filters",
        }
    ),
}

_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)
_VI_UNACCENTED_STATUTORY_RE = re.compile(
    r"\b(?:vi\s+dien\s+tu|han\s+muc|du\s+lieu\s+ca\s+nhan|trung\s+gian\s+thanh\s+toan|"
    r"muc\s+phat|xu\s+phat|vi\s+pham|quy\s+dinh|xuyen\s+bien\s+gioi|danh\s+gia\s+tac\s+dong|"
    r"giay\s+phep|ngan\s+hang|thanh\s+toan|nap\s+tien|rut\s+tien|tra\s+lai|so\s+du|"
    r"doanh\s+nghiep|ho\s+kinh\s+doanh|hieu\s+luc|chuyen\s+tiep|dieu\s+\d+|khoan\s+\d+|"
    r"thong\s+tu|nghi\s+dinh|luat\s+bao\s+ve|\bv76\b|\bl91\b)\b"
)
_EN_PROSE_WORD_RE = re.compile(
    r"\b(?:the|for|of|with|from|under|whether|through|between|within|without|into|"
    r"rules?|regulations?|regulatory|statutory|monthly|maximum|minimum|administrative|"
    r"unlawful|transfer|personal|payments?|providers?|intermediary|accounts?|balances?|"
    r"amounts?|individual|users?|acceptors?|customers?|obligations?|exemptions?)\b",
    re.IGNORECASE,
)


def _parse_plan_draft(response: LLMResponse) -> ExecutionPlan | None:
    return parse_llm_json_model(response, ExecutionPlan)


def _canonical_bi_filter(dim_key: Any, raw_vals: Any) -> tuple[BIDimension, list[str]] | None:
    dim = _VALID_BI_DIMENSIONS.get(str(dim_key).strip().lower())
    if dim is None:
        return None
    values = raw_vals if isinstance(raw_vals, list) else [raw_vals]
    canonical: list[str] = []
    for value in values:
        mapped = (
            _VALID_BI_VALUES[dim].get(value.strip().lower()) if isinstance(value, str) else None
        )
        if mapped is None:
            return None
        if mapped not in canonical:
            canonical.append(mapped)
    return (dim, canonical) if canonical else None


def _merge_bi_filter(filters: dict[str, list[str]], dim_key: Any, raw_vals: Any) -> bool:
    parsed = _canonical_bi_filter(dim_key, raw_vals)
    if parsed is None:
        return False
    dim, values = parsed
    if dim in filters and set(filters[dim]) != set(values):
        return False
    filters.setdefault(dim, values)
    return True


def _set_consistent_bi_arg(out: dict[str, Any], name: str, value: Any) -> bool:
    if name in out and out[name] != value:
        return False
    out[name] = value
    return True


def _apply_bi_arg_entry(
    out: dict[str, Any],
    filters: dict[str, list[str]],
    allowed: frozenset[str],
    key: str,
    value: Any,
) -> bool:
    name = key[: -len("_date")] if key.endswith("_date") and key[:-5] in allowed else key
    if name == "filters":
        if value is None:
            return True
        return isinstance(value, dict) and all(
            _merge_bi_filter(filters, fk, fv) for fk, fv in value.items()
        )
    if name == "metric_id" and isinstance(value, str) and value.strip().lower() == "revenue":
        ok = _set_consistent_bi_arg(out, name, "Revenue")
    elif name == "dimension" and isinstance(value, str):
        ok = _set_consistent_bi_arg(
            out, name, _VALID_BI_DIMENSIONS.get(value.strip().lower(), value)
        )
    elif name in allowed:
        ok = _set_consistent_bi_arg(out, name, value)
    elif str(key).strip().lower() in _VALID_BI_DIMENSIONS:
        ok = _merge_bi_filter(filters, key, value)
    else:
        ok = False
    return ok


def _canonicalize_bi_args(tool: str, args: dict[str, Any]) -> dict[str, Any] | None:
    """Map LLM spellings onto the BI tool contract; None when any key cannot be mapped.

    A filter written outside ``filters`` or with lowercase keys / scalar values is kept as a
    filter, never dropped, so a plan cannot silently widen the segment it computes over. Two
    spellings of one argument must agree, otherwise the subtask is rejected.
    """
    if tool == "describe_dataset":
        # Zero-argument tool: a scoped call means the planner wanted a metric, not metadata.
        return {} if all(key == "metric_id" for key in args) else None
    allowed = _BI_ARG_KEYS.get(tool)
    if allowed is None:
        return None
    out: dict[str, Any] = {}
    filters: dict[str, list[str]] = {}
    for key, value in args.items():
        if not _apply_bi_arg_entry(out, filters, allowed, key, value):
            return None
    if filters:
        out["filters"] = filters
    return out


def _is_valid_bi_filters(filters: Any) -> bool:
    if filters is None:
        return True
    if not isinstance(filters, dict):
        return False
    for dim_key, dim_vals in filters.items():
        if dim_key not in _VALID_BI_VALUES or not isinstance(dim_vals, list) or not dim_vals:
            return False
        allowed = set(_VALID_BI_VALUES[dim_key].values())
        if not all(isinstance(v, str) and v in allowed for v in dim_vals):
            return False
    return True


def _has_iso_dates(args: dict[str, Any], keys: tuple[str, ...]) -> bool:
    return all(isinstance(args.get(k), str) and bool(_ISO_DATE_RE.fullmatch(args[k])) for k in keys)


def _is_valid_bi_args(tool: str, args: dict[str, Any]) -> bool:
    if tool == "describe_dataset":
        return True
    if args.get("metric_id") != "Revenue" or not _is_valid_bi_filters(args.get("filters")):
        return False
    if tool == "aggregate_metric":
        return _has_iso_dates(args, ("start", "end"))
    if tool in ("compare_periods", "breakdown_change"):
        dates_ok = _has_iso_dates(
            args, ("previous_start", "previous_end", "current_start", "current_end")
        )
        return dates_ok and (
            tool != "breakdown_change" or args.get("dimension") in _VALID_BI_VALUES
        )
    return False


def _alloc_unique_subtask_id(raw_id: str, used_ids: set[str]) -> str:
    base = raw_id.strip() or "task"
    candidate = base
    suffix = 1
    while candidate in used_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate


def _dag_can_reach(adj: dict[str, list[str]], start: str, target: str) -> bool:
    if start == target:
        return True
    visited: set[str] = {start}
    queue: deque[str] = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in adj.get(node, ()):
            if nxt == target:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def _is_english_only_legal_query(query_text: str) -> bool:
    if _VI_DIACRITIC_RE.search(unicodedata.normalize("NFC", query_text)):
        return False
    if _VI_UNACCENTED_STATUTORY_RE.search(fold_ascii(query_text)):
        return False
    return len(_EN_PROSE_WORD_RE.findall(query_text)) >= 2
