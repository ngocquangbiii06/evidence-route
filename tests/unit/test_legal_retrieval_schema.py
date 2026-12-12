"""Contract checks for the frozen clean-room legal retrieval cases."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from evidence_route.legal.validation import (
    is_fictional_vimay,
    is_personal_case_query,
    make_legal_evidence_id,
    validate_lookup_args,
)
from evidence_route.shared.text_norm import fold_ascii
from scripts.v35_retrieval_metrics import (
    LegalRetrievalCase,
    aggregate_retrieval_metrics,
    load_legal_retrieval_cases,
    score_retrieval_case,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "legal_retrieval_v35.jsonl"
CORPUS = ROOT / "data" / "replay" / "legal_chunks.json"
TUNE_DATASETS = tuple(
    ROOT / "eval" / "datasets" / name for name in ("dev_v3_tune.jsonl", "dev_tune.jsonl")
)
PARAPHRASE_CITATION = re.compile(
    r"\bdieu\s+\d|\bkhoan\s+\d|\b(?:thong\s+tu|nghi\s+dinh)\s+(?:so\s+)?\d"
    r"|\bv76\b|\bl91\b|vbhn|qh15|\b\d{1,3}/\d{4}\b"
)


def _folded_sixgrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", fold_ascii(text))
    return {tuple(words[index : index + 6]) for index in range(len(words) - 5)}


@pytest.mark.parametrize("raw", [b"", b" \t\r\n\n"])
def test_empty_retrieval_benchmark_is_invalid(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="must contain at least one case"):
        load_legal_retrieval_cases(path)


def test_v35_retrieval_fixture_schema_and_clause_existence() -> None:
    raw = FIXTURE.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in raw and raw.endswith(b"\n")
    lines = raw.decode("utf-8").splitlines()
    assert len(lines) == 72
    for line in lines:
        assert set(json.loads(line)) == {"query_id", "cohort", "query", "expected_articles"}

    cases = load_legal_retrieval_cases(FIXTURE)
    passages: list[dict[str, str]] = json.loads(CORPUS.read_text(encoding="utf-8"))["passages"]
    refs = {passage["ref"] for passage in passages}
    reference_spans = {span for passage in passages for span in _folded_sixgrams(passage["quote"])}
    for path in TUNE_DATASETS:
        with path.open(encoding="utf-8") as dataset:
            for line in dataset:
                reference_spans.update(_folded_sixgrams(json.loads(line)["query"]))

    for cohort, prefix, count in (
        ("paraphrase", "para", 40),
        ("direct_citation", "cite", 20),
        ("out_of_scope", "oos", 12),
    ):
        group = [case for case in cases if case.cohort == cohort]
        assert {case.query_id for case in group} == {
            f"v35_{prefix}_{index:03d}" for index in range(1, count + 1)
        }
        if cohort != "out_of_scope":
            source_counts: Counter[str] = Counter()
            for case in group:
                docs = {ref.split(":", 1)[0] for ref in case.expected_articles}
                assert len(docs) == 1, case.query_id
                source_counts.update(docs)
            assert source_counts == {"V76": count // 2, "L91": count // 2}

    for case in cases:
        assert validate_lookup_args(case.query, 5) == case.query
        assert not is_personal_case_query(case.query), case.query_id
        assert not is_fictional_vimay(case.query), case.query_id
        assert set(case.expected_articles) <= refs, case.query_id
        assert len(set(case.expected_articles)) == len(case.expected_articles), case.query_id
        if case.cohort == "paraphrase":
            assert not PARAPHRASE_CITATION.search(fold_ascii(case.query)), case.query_id
            query_spans = _folded_sixgrams(case.query)
            assert query_spans, case.query_id
            assert not (overlap := query_spans & reference_spans), (
                case.query_id,
                sorted(overlap),
            )


def test_direct_citation_companion_clauses() -> None:
    direct = [
        case for case in load_legal_retrieval_cases(FIXTURE) if case.cohort == "direct_citation"
    ]
    compound = {
        frozenset(case.expected_articles) for case in direct if len(case.expected_articles) > 1
    }
    assert compound == {
        frozenset(("L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5")),
        frozenset(("V76:Điều 26 khoản 1", "V76:Điều 26 khoản 3")),
        frozenset(("L91:Điều 8 khoản 6", "L91:Điều 8 khoản 5")),
        frozenset(("L91:Điều 38 khoản 1", "L91:Điều 38 khoản 2")),
    }
    singles = [
        case.expected_articles[0].split(" khoản ", 1)[0]
        for case in direct
        if len(case.expected_articles) == 1
    ]
    assert len(singles) == len(set(singles)) == 16


def test_compound_hits_deduplicate_evidence_before_cutoff() -> None:
    first = "L91:Điều 8 khoản 4"
    second = "L91:Điều 8 khoản 5"
    case = LegalRetrievalCase(
        query_id="compound",
        cohort="direct_citation",
        query="Theo L91, Điều 8 khoản 4 và khoản 5 quy định gì về trần phạt?",
        expected_articles=(first, second),
    )
    first_hit = (make_legal_evidence_id(first, "first clause"), first)
    second_hit = (make_legal_evidence_id(second, "second clause"), second)
    unrelated = ("EV_RAG_0000000000000000", "L91:Điều 9 khoản 1")

    partial = score_retrieval_case(case, [first_hit, first_hit, unrelated, second_hit], k=2)
    full = score_retrieval_case(case, [first_hit, first_hit, second_hit], k=2)
    ranked_second = score_retrieval_case(case, [unrelated, unrelated, second_hit], k=2)
    assert partial.retrieved_count == full.retrieved_count == 2
    assert (partial.recall_at_k, partial.all_clauses_hit_at_k) == (0.5, 0.0)
    assert (full.recall_at_k, full.all_clauses_hit_at_k) == (1.0, 1.0)
    assert partial.mrr_at_k == full.mrr_at_k == 1.0
    assert ranked_second.mrr_at_k == 0.5
    summary = aggregate_retrieval_metrics([partial, full])["direct_citation"]
    assert (summary.recall_at_k, summary.all_clauses_hit_at_k) == (0.75, 0.5)
    assert summary.mrr_at_k == 1.0


@pytest.mark.parametrize("wrong_ref", ["V76:Điều 8 khoản 1", "V76:Điều 8 khoản 4"])
def test_same_article_in_wrong_document_is_a_miss(wrong_ref: str) -> None:
    case = LegalRetrievalCase(
        query_id="wrong_document",
        cohort="direct_citation",
        query="Điều 8 khoản 4 của L91 tính trần phạt theo doanh thu năm nào?",
        expected_articles=("L91:Điều 8 khoản 4",),
    )
    score = score_retrieval_case(case, [("EV_RAG_0000000000000001", wrong_ref)])
    assert (score.recall_at_k, score.all_clauses_hit_at_k, score.mrr_at_k) == (0.0, 0.0, 0.0)


def test_backend_error_does_not_count_as_a_clean_negative() -> None:
    case = LegalRetrievalCase(
        query_id="negative",
        cohort="out_of_scope",
        query="Lãi suất vay ngân hàng ngắn hạn bị giới hạn thế nào?",
    )
    error = score_retrieval_case(case, [], status="error")
    clean = score_retrieval_case(case, [])
    false_hit = score_retrieval_case(case, [("EV_RAG_0000000000000002", "V76:Điều 25 khoản 5")])
    assert error.backend_error and error.false_hit is None
    summary = aggregate_retrieval_metrics([error, clean, false_hit])["out_of_scope"]
    assert summary.case_count == 3
    assert (
        summary.backend_error_count == summary.clean_negative_count == summary.false_hit_count == 1
    )
    assert summary.false_hit_rate == 0.5
