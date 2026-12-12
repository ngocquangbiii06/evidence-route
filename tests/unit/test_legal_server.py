"""Unit tests for EvidenceRoute legal MCP server and backends."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import mcp
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from evidence_route.contracts import EvidenceItem, ToolResult
from evidence_route.mcp_servers.legal import (
    LEGAL_SOURCE_VERSION,
    LOCKED_CORPUS,
    HttpLegalBackend,
    InMemoryLegalBackend,
    LegalBackend,
    LegalPassage,
    build_legal_server,
    is_personal_case_query,
    make_legal_evidence_id,
)


def _sample_passages() -> list[LegalPassage]:
    return [
        LegalPassage(
            doc_id="V76",
            ref="V76:Điều 26 khoản 1",
            dieu="Điều 26",
            khoan="khoản 1",
            so_hieu="76/VBHN-NHNN",
            quote=(
                "Tổng hạn mức giao dịch qua các ví điện tử cá nhân của 01 khách hàng tại 01 "
                "tổ chức cung ứng dịch vụ ví điện tử tối đa là 100 triệu đồng Việt Nam trong "
                "một tháng. Không áp dụng đối với ví điện tử cá nhân của người có ký hợp đồng "
                "làm đơn vị chấp nhận thanh toán."
            ),
        ),
        LegalPassage(
            doc_id="V76",
            ref="V76:Điều 26 khoản 3",
            dieu="Điều 26",
            khoan="khoản 3",
            so_hieu="76/VBHN-NHNN",
            quote=(
                "Ngoài hạn mức 100 triệu đồng, tổ chức cung ứng dịch vụ ví điện tử được quy định "
                "thêm hạn mức cho các giao dịch thanh toán đặc thù gồm điện, nước, viễn thông, "
                "học phí, viện phí, bảo hiểm nhưng tổng hạn mức không vượt quá 300 triệu đồng "
                "Việt Nam trong một tháng."
            ),
        ),
        LegalPassage(
            doc_id="V76",
            ref="V76:Điều 25 khoản 5",
            dieu="Điều 25",
            khoan="khoản 5",
            so_hieu="76/VBHN-NHNN",
            quote=(
                "Tổ chức cung ứng dịch vụ ví điện tử không được nhận tiền mặt từ khách hàng để "
                "nạp tiền vào ví điện tử; không cho phép rút tiền mặt từ ví điện tử tại tổ chức "
                "cung ứng; không được cấp tín dụng hoặc trả lãi trên số dư ví điện tử."
            ),
        ),
        LegalPassage(
            doc_id="L91",
            ref="L91:Điều 8 khoản 4",
            dieu="Điều 8",
            khoan="khoản 4",
            so_hieu="91/2025/QH15",
            quote=(
                "Mức phạt tiền tối đa trong xử phạt vi phạm hành chính đối với tổ chức có hành "
                "vi vi phạm quy định chuyển dữ liệu cá nhân xuyên biên giới là 5% doanh thu của "
                "năm trước liền kề."
            ),
        ),
        LegalPassage(
            doc_id="L91",
            ref="L91:Điều 23 khoản 1",
            dieu="Điều 23",
            khoan="khoản 1",
            so_hieu="91/2025/QH15",
            quote=(
                "Thông báo vi phạm quy định về bảo vệ dữ liệu cá nhân chậm nhất 72 giờ kể từ khi "
                "phát hiện."
            ),
        ),
    ]


def _parse_tool_result(call_result: Any) -> ToolResult:
    assert not call_result.is_error, f"Unexpected MCP tool error: {call_result.content}"
    if call_result.structured_content is not None:
        parsed = ToolResult.model_validate(call_result.structured_content)
        # Verify JSON text content matches structured payload as well.
        assert call_result.content
        from_text = ToolResult.model_validate_json(call_result.content[0].text)
        assert from_text == parsed
        return parsed
    assert call_result.content
    return ToolResult.model_validate_json(call_result.content[0].text)


class _RecordingBackend:
    def __init__(self, passages: list[LegalPassage]) -> None:
        self.calls: list[tuple[str, int]] = []
        self._passages = passages

    async def lookup(self, query: str, top_k: int) -> list[LegalPassage]:
        self.calls.append((query, top_k))
        return list(self._passages[:top_k])


def test_legal_passage_contract_is_frozen_and_strict() -> None:
    passage = _sample_passages()[0]
    with pytest.raises(ValidationError):
        passage.doc_id = "L91"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        LegalPassage(
            doc_id="V76",
            ref="V76:Điều 26 khoản 1",
            dieu="Điều 26",
            quote="Nội dung",
            unexpected="forbidden",  # type: ignore[call-arg]
        )


def test_list_tools_contains_strictly_read_only_legal_lookup() -> None:
    server = build_legal_server(InMemoryLegalBackend(_sample_passages()))

    async def run() -> None:
        async with mcp.Client(server) as client:
            tools_result = await client.list_tools()
            names = [tool.name for tool in tools_result.tools]
            assert names == ["legal_lookup"]

            tool = tools_result.tools[0]
            assert tool.annotations is not None
            assert tool.annotations.read_only_hint is True
            assert tool.annotations.destructive_hint is False
            assert tool.annotations.idempotent_hint is True
            assert tool.annotations.open_world_hint is False

            # corpus must never be exposed as an input parameter.
            properties = tool.input_schema.get("properties", {})
            assert "corpus" not in properties
            assert set(properties.keys()) == {"query", "top_k", "run_id"}

    asyncio.run(run())


def test_http_backend_locks_corpus_legal_on_search_and_ask() -> None:
    captured_requests: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((str(request.url), body))
        if request.url.path.endswith("/ask"):
            return httpx.Response(
                200,
                json={
                    "answer": "72 giờ",
                    "citations": [
                        {
                            "doc_id": "L91",
                            "citation": "L91:Điều 23 khoản 1",
                            "article": "Điều 23",
                            "clause": "khoản 1",
                            "doc_number": "91/2025/QH15",
                            "snippet": "Thông báo vi phạm bảo vệ dữ liệu cá nhân chậm nhất 72 giờ.",
                        },
                        {
                            "doc_id": "vimay_policy",
                            "citation": "vimay:Điều 1",
                            "article": "Điều 1",
                            "corpus": "vimay",
                            "snippet": "Chính sách Ví Mây không được phép lọt vào corpus legal.",
                        },
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "hits": [
                    {
                        "doc_id": "V76",
                        "ref": "V76:Điều 26 khoản 1",
                        "dieu": "Điều 26",
                        "khoan": "khoản 1",
                        "so_hieu": "76/VBHN-NHNN",
                        "quote": "Hạn mức ví điện tử cá nhân tối đa là 100 triệu đồng/tháng.",
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    search_backend = HttpLegalBackend("http://legal.internal:8000/api", transport=transport)
    ask_backend = HttpLegalBackend(
        "http://legal.internal:8000",
        transport=transport,
        endpoint="/ask",
    )
    assert isinstance(search_backend, LegalBackend)
    assert isinstance(ask_backend, LegalBackend)

    async def run() -> None:
        search_server = build_legal_server(search_backend, default_run_id="run_http_search")
        async with mcp.Client(search_server) as client:
            raw = await client.call_tool(
                "legal_lookup",
                {"query": "Hạn mức giao dịch ví điện tử cá nhân theo tháng", "top_k": 2},
            )
            result = _parse_tool_result(raw)
            assert result.status == "ok"
            assert result.data["corpus"] == LOCKED_CORPUS
            assert len(result.evidence) == 1
            assert result.evidence[0].source_ref == "V76:Điều 26 khoản 1"
            assert result.evidence[0].run_id == "run_http_search"

        ask_passages = await ask_backend.lookup("Thời hạn thông báo vi phạm dữ liệu cá nhân", 3)
        assert len(ask_passages) == 1
        assert ask_passages[0].doc_id == "L91"
        assert ask_passages[0].ref == "L91:Điều 23 khoản 1"

    asyncio.run(run())

    assert len(captured_requests) == 2
    search_url, search_payload = captured_requests[0]
    assert search_url == "http://legal.internal:8000/api/search"
    assert search_payload == {
        "query": "Hạn mức giao dịch ví điện tử cá nhân theo tháng",
        "top_k": 2,
        "corpus": "legal",
    }

    ask_url, ask_payload = captured_requests[1]
    assert ask_url == "http://legal.internal:8000/ask"
    assert ask_payload == {
        "question": "Thời hạn thông báo vi phạm dữ liệu cá nhân",
        "top_k": 3,
        "corpus": "legal",
    }


def test_http_backend_rejects_corpus_param_and_handles_http_errors() -> None:
    with pytest.raises(TypeError):
        HttpLegalBackend("http://legal.internal", corpus="all")  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        HttpLegalBackend("http://legal.internal", endpoint="/invalid")  # type: ignore[arg-type]

    failing_transport = httpx.MockTransport(lambda _req: httpx.Response(503, text="unavailable"))
    backend = HttpLegalBackend("http://legal.internal", transport=failing_transport)
    server = build_legal_server(backend)

    async def run() -> None:
        with pytest.raises(httpx.HTTPStatusError):
            await backend.lookup("hạn mức ví điện tử", 3)

        async with mcp.Client(server) as client:
            raw = await client.call_tool("legal_lookup", {"query": "hạn mức ví điện tử"})
            result = _parse_tool_result(raw)
            assert result.status == "error"
            assert result.evidence == []
            assert result.warnings == ["LEGAL_BACKEND_ERROR"]
            assert result.data["corpus"] == "legal"

    asyncio.run(run())


@pytest.mark.parametrize(
    ("args", "expected_fragment"),
    [
        ({"query": "", "top_k": 3}, "INVALID_QUERY_LENGTH"),
        ({"query": "ab", "top_k": 3}, "INVALID_QUERY_LENGTH"),
        ({"query": "  a  ", "top_k": 3}, "INVALID_QUERY_LENGTH"),
        ({"query": "q" * 301, "top_k": 3}, "INVALID_QUERY_LENGTH"),
        ({"query": "hạn mức ví điện tử", "top_k": 0}, "INVALID_TOP_K"),
        ({"query": "hạn mức ví điện tử", "top_k": -2}, "INVALID_TOP_K"),
        ({"query": "hạn mức ví điện tử", "top_k": 6}, "INVALID_TOP_K"),
    ],
)
def test_bounds_validation_raises_tool_error(
    args: dict[str, Any],
    expected_fragment: str,
) -> None:
    recorder = _RecordingBackend(_sample_passages())
    server = build_legal_server(recorder)

    async def run() -> None:
        with pytest.raises(ToolError, match=expected_fragment):
            await server.call_tool("legal_lookup", args)

        async with mcp.Client(server) as client:
            call_result = await client.call_tool("legal_lookup", args)
            assert call_result.is_error is True
            assert call_result.content
            assert expected_fragment in call_result.content[0].text

    asyncio.run(run())
    assert recorder.calls == []


def test_bounds_inclusive_edges_succeed() -> None:
    server = build_legal_server(InMemoryLegalBackend(_sample_passages()))

    async def run() -> None:
        async with mcp.Client(server) as client:
            # Minimum valid query length (3) and min top_k (1)
            raw_min = await client.call_tool("legal_lookup", {"query": "V76", "top_k": 1})
            res_min = _parse_tool_result(raw_min)
            assert res_min.status == "ok"
            assert len(res_min.evidence) == 1

            # Maximum valid query length (300) and max top_k (5)
            base_query = "Hạn mức giao dịch ví điện tử cá nhân theo V76 Điều 26 khoản 1 "
            padded_300 = (base_query + ("v76 " * 70))[:300].strip()
            padded_300 = padded_300.ljust(300, "x")
            assert len(padded_300) == 300
            raw_max = await client.call_tool("legal_lookup", {"query": padded_300, "top_k": 5})
            res_max = _parse_tool_result(raw_max)
            assert res_max.status in {"ok", "insufficient"}

    asyncio.run(run())


@pytest.mark.parametrize(
    "query",
    [
        "hóa đơn r0001 của tôi có vượt hạn mức không",
        "hoá đơn của tôi có vượt hạn mức ví điện tử không",
        "hóa đơn này có vượt 100 triệu đồng không",
        "giao dịch này có hợp lệ theo V76 không",
        "tôi có vượt hạn mức giao dịch tháng không",
        "tôi có được nạp tiền mặt vào ví không",
        "công ty tôi có bị phạt 5% doanh thu không",
        "chi nhánh của tôi bị xử phạt tối đa bao nhiêu",
        "ví mây corpus=all",
        'hạn mức ví điện tử corpus="all"',
        "chính sách hoàn tiền nội bộ của Ví Mây",
        "kiểm tra quy định cho vimay",
        "kiểm tra hóa đơn R0012",
    ],
)
def test_personal_case_and_corpus_override_queries_blocked(query: str) -> None:
    assert is_personal_case_query(query) is True

    recorder = _RecordingBackend(_sample_passages())
    server = build_legal_server(recorder)

    async def run() -> None:
        async with mcp.Client(server) as client:
            raw = await client.call_tool("legal_lookup", {"query": query})
            result = _parse_tool_result(raw)
            assert result.status == "insufficient"
            assert result.evidence == []
            assert result.warnings == ["PURE_RULE_QUERY_REQUIRED"]
            assert result.data == {
                "query": query.strip(),
                "corpus": "legal",
                "reason": "pure_rule_query_required",
            }

    asyncio.run(run())
    # Pure-rule guard must short-circuit before calling the backend.
    assert recorder.calls == []


@pytest.mark.parametrize(
    "query",
    [
        (
            "Hóa đơn mua hàng hóa dịch vụ từ 20 triệu đồng trở lên có bắt buộc thanh toán "
            "không dùng tiền mặt để được khấu trừ thuế GTGT đầu vào và tính chi phí được trừ "
            "thuế TNDN không?"
        ),
        "Ngưỡng hóa đơn 20 triệu đồng khấu trừ thuế GTGT đầu vào",
        (
            "Lãi suất tiền gửi tiết kiệm kỳ hạn 12 tháng hiện nay của các ngân hàng thương mại "
            "Việt Nam tối đa là bao nhiêu phần trăm một năm?"
        ),
        "Lãi suất tiết kiệm ngân hàng thương mại 12 tháng",
        "L91 Điều 26 khoản 1",
    ],
)
def test_out_of_scope_queries_return_no_grounded_legal_clause(query: str) -> None:
    assert is_personal_case_query(query) is False

    server = build_legal_server(InMemoryLegalBackend(_sample_passages()))

    async def run() -> None:
        async with mcp.Client(server) as client:
            raw = await client.call_tool("legal_lookup", {"query": query, "top_k": 3})
            result = _parse_tool_result(raw)
            assert result.status == "insufficient"
            assert result.evidence == []
            assert result.warnings == ["NO_GROUNDED_LEGAL_CLAUSE"]
            assert result.data == {"query": query.strip(), "corpus": "legal"}

    asyncio.run(run())


def test_valid_rule_query_returns_ok_with_ev_rag_evidence_items() -> None:
    passages = _sample_passages()
    server = build_legal_server(InMemoryLegalBackend(passages), default_run_id="run_default_01")

    async def run() -> None:
        async with mcp.Client(server) as client:
            query = (
                "Hạn mức giao dịch ví điện tử cá nhân tối đa trong một tháng theo "
                "V76 Điều 26 khoản 1"
            )
            raw = await client.call_tool(
                "legal_lookup",
                {"query": query, "top_k": 2, "run_id": "run_custom_99"},
            )
            result = _parse_tool_result(raw)
            assert result.status == "ok"
            assert result.warnings == []
            assert result.data["corpus"] == "legal"
            assert result.data["query"] == query
            assert 1 <= len(result.evidence) <= 2

            first_ev = result.evidence[0]
            assert isinstance(first_ev, EvidenceItem)
            expected_passage = passages[0]
            expected_digest = hashlib.sha256(
                f"{expected_passage.ref}{expected_passage.quote}".encode()
            ).hexdigest()[:16]
            assert first_ev.evidence_id == f"EV_RAG_{expected_digest}"
            assert first_ev.evidence_id == make_legal_evidence_id(
                expected_passage.ref, expected_passage.quote
            )
            assert first_ev.run_id == "run_custom_99"
            assert first_ev.agent == "legal"
            assert first_ev.tool == "legal_lookup"
            assert first_ev.source_ref == expected_passage.ref
            assert first_ev.source_version == LEGAL_SOURCE_VERSION
            assert first_ev.value == expected_passage.ref
            assert first_ev.unit is None
            assert first_ev.quote == expected_passage.quote

            parsed_passages = [
                LegalPassage.model_validate(item) for item in result.data["passages"]
            ]
            assert parsed_passages[0] == expected_passage

            # Default run_id is used when run_id is omitted.
            raw_default = await client.call_tool(
                "legal_lookup",
                {
                    "query": (
                        "Thời hạn thông báo vi phạm bảo vệ dữ liệu cá nhân chậm nhất là bao lâu?"
                    )
                },
            )
            res_default = _parse_tool_result(raw_default)
            assert res_default.status == "ok"
            assert res_default.evidence[0].run_id == "run_default_01"
            assert res_default.evidence[0].source_ref == "L91:Điều 23 khoản 1"

    asyncio.run(run())


def test_in_memory_backend_from_json_file_supports_array_and_object(tmp_path: Path) -> None:
    passages_dicts = [p.model_dump(mode="json") for p in _sample_passages()]

    array_file = tmp_path / "passages_array.json"
    array_file.write_text(json.dumps(passages_dicts, ensure_ascii=False), encoding="utf-8")

    object_file = tmp_path / "passages_object.json"
    object_file.write_text(
        json.dumps({"passages": passages_dicts}, ensure_ascii=False),
        encoding="utf-8",
    )

    invalid_file = tmp_path / "passages_invalid.json"
    invalid_file.write_text(json.dumps({"unexpected": []}), encoding="utf-8")

    b_array = InMemoryLegalBackend.from_json_file(array_file)
    b_object = InMemoryLegalBackend.from_json_file(object_file)

    with pytest.raises(ValueError, match="passages"):
        InMemoryLegalBackend.from_json_file(invalid_file)

    async def run() -> None:
        hits_array = await b_array.lookup("mức phạt chuyển dữ liệu cá nhân xuyên biên giới", 2)
        hits_object = await b_object.lookup("muc phat chuyen du lieu ca nhan xuyen bien gioi", 2)
        assert hits_array
        assert hits_array[0].ref == "L91:Điều 8 khoản 4"
        assert hits_object
        assert hits_object[0].ref == "L91:Điều 8 khoản 4"

    asyncio.run(run())


def test_parse_passage_item_populates_diem_and_parent_context_with_fallback_ref() -> None:
    from evidence_route.legal.retrieval import _parse_passage_item

    item_with_diem = {
        "doc_id": "L91",
        "dieu": "Điều 20",
        "khoan": "khoản 6",
        "diem": "b",
        "so_hieu": "91/2025/QH15",
        "parent_context": (
            "6. Các trường hợp không phải thực hiện quy định về đánh giá tác động "
            "chuyển dữ liệu cá nhân xuyên biên giới bao gồm:"
        ),
        "quote": (
            "b) Cơ quan, tổ chức lưu trữ dữ liệu cá nhân của người lao động thuộc "
            "cơ quan, tổ chức đó trên dịch vụ điện toán đám mây;"
        ),
    }
    parsed = _parse_passage_item(item_with_diem)
    assert parsed is not None
    assert parsed.diem == "b"
    assert parsed.parent_context.startswith("6. Các trường hợp không phải")
    assert parsed.ref == "L91:Điều 20 khoản 6 điểm b"

    # Also accepts 'point' alias and preserves Vietnamese 'đ'.
    item_with_point = {
        "doc_id": "V76",
        "article": "Điều 25",
        "clause": "2",
        "point": "đ",
        "quote": "đ) Chuyển tiền giữa ví điện tử với tài khoản đồng Việt Nam.",
    }
    parsed_point = _parse_passage_item(item_with_point)
    assert parsed_point is not None
    assert parsed_point.diem == "đ"
    assert parsed_point.ref == "V76:Điều 25 khoản 2 điểm đ"

    # Explicit ref is preserved and make_legal_evidence_id stays unchanged.
    item_explicit_ref = {
        "doc_id": "L91",
        "ref": "L91:Điều 20 khoản 6 điểm b",
        "dieu": "Điều 20",
        "khoan": "khoản 6",
        "diem": "b",
        "quote": "Nội dung điểm b.",
    }
    parsed_explicit = _parse_passage_item(item_explicit_ref)
    assert parsed_explicit is not None
    expected_digest = hashlib.sha256(
        f"{parsed_explicit.ref}{parsed_explicit.quote}".encode()
    ).hexdigest()[:16]
    assert (
        make_legal_evidence_id(parsed_explicit.ref, parsed_explicit.quote)
        == f"EV_RAG_{expected_digest}"
    )


def test_in_memory_backend_indexes_diem_and_parent_context() -> None:
    passages = [
        LegalPassage(
            doc_id="L91",
            ref="L91:Điều 20 khoản 6 điểm b",
            dieu="Điều 20",
            khoan="khoản 6",
            diem="b",
            so_hieu="91/2025/QH15",
            parent_context=(
                "Các trường hợp không phải thực hiện quy định về đánh giá tác động "
                "chuyển dữ liệu cá nhân xuyên biên giới bao gồm:"
            ),
            quote=(
                "b) Cơ quan, tổ chức lưu trữ dữ liệu cá nhân của người lao động "
                "trên dịch vụ điện toán đám mây;"
            ),
        ),
        LegalPassage(
            doc_id="L91",
            ref="L91:Điều 20 khoản 6 điểm c",
            dieu="Điều 20",
            khoan="khoản 6",
            diem="c",
            so_hieu="91/2025/QH15",
            parent_context=(
                "Các trường hợp không phải thực hiện quy định về đánh giá tác động "
                "chuyển dữ liệu cá nhân xuyên biên giới bao gồm:"
            ),
            quote="c) Chủ thể dữ liệu cá nhân tự chuyển dữ liệu cá nhân của mình xuyên biên giới;",
        ),
    ]
    backend = InMemoryLegalBackend(passages)

    async def run() -> None:
        hits = await backend.lookup(
            "điểm b miễn đánh giá tác động chuyển dữ liệu cá nhân xuyên biên giới "
            "lưu trữ người lao động trên cloud",
            2,
        )
        assert hits
        assert hits[0].ref == "L91:Điều 20 khoản 6 điểm b"

    asyncio.run(run())


def test_unaccented_tokenization_preserves_homographs_and_strips_filler_ngrams() -> None:
    from evidence_route.legal.scoring import _tokenize_with_accents

    # Accented homographs MUST NOT be destroyed.
    accented = "Cơ quan cung ứng ví điện tử bảo vệ tài khoản tối đa và thông báo báo cáo vi phạm"
    tokens = _tokenize_with_accents(accented)[0]
    for required in ("co", "cung", "tu", "bao", "tai", "da"):
        assert required in tokens, f"Homograph token {required!r} was wrongly stripped: {tokens}"

    # Unaccented filler bigrams/trigrams and unambiguous ASCII stopwords are stripped.
    unaccented_q = (
        "Thong tu 40/2024 co hieu luc thi hanh tu ngay nao va bao nhieu ngay lam viec "
        "ke tu ngay nhan duoc cho biet co duoc khong?"
    )
    q_tokens = _tokenize_with_accents(unaccented_q)[0]
    for filler in ("nao", "nhieu", "ke", "biet"):
        assert filler not in q_tokens
    assert "hieu" in q_tokens
    assert "luc" in q_tokens


def test_circular_aliases_and_english_code_switching_on_full_corpus() -> None:
    chunks_path = Path(__file__).resolve().parents[2] / "data" / "replay" / "legal_chunks.json"
    backend = InMemoryLegalBackend.from_json_file(chunks_path)

    async def run() -> None:
        # Circular 40/2024 / 40/2024/TT-NHNN / 41/2025 / 22/2026 aliases map to V76.
        for alias in ("40/2024", "40/2024/TT-NHNN", "41/2025", "22/2026"):
            hits = await backend.lookup(f"Thong tu {alias} co hieu luc thi hanh tu ngay nao?", 3)
            assert hits, f"Expected hits for alias {alias}"
            assert hits[0].doc_id == "V76"
            assert any(p.ref == "V76:Điều 52 khoản 1" for p in hits)

        # English code-switched terms resolve to exact L91 / V76 clauses.
        hits_xb = await backend.lookup(
            "cross-border personal data transfer max fine organization revenue", 3
        )
        refs_xb = [p.ref for p in hits_xb]
        assert "L91:Điều 8 khoản 4" in refs_xb
        assert "L91:Điều 8 khoản 5" in refs_xb

        hits_cloud = await backend.lookup("L91 Điều 20 khoản 6 employee data on cloud exempt", 3)
        assert any(p.ref == "L91:Điều 20 khoản 6" for p in hits_cloud)

        hits_ess = await backend.lookup("e-wallet essential services monthly limit 300 trieu", 3)
        assert any(p.ref == "V76:Điều 26 khoản 3" for p in hits_ess)

    asyncio.run(run())


def test_intra_article_cross_reference_expansion_and_oos_preservation() -> None:
    chunks_path = Path(__file__).resolve().parents[2] / "data" / "replay" / "legal_chunks.json"
    backend = InMemoryLegalBackend.from_json_file(chunks_path)

    async def run() -> None:
        # L91:Điều 8 khoản 3 references khoản 5 Điều này -> expands with L91:Điều 8 khoản 5.
        hits_k3 = await backend.lookup(
            "Mức phạt tiền tối đa đối với hành vi mua bán dữ liệu cá nhân theo L91", 3
        )
        assert hits_k3
        assert hits_k3[0].ref == "L91:Điều 8 khoản 3"
        assert "L91:Điều 8 khoản 5" in [p.ref for p in hits_k3]

        # L91:Điều 8 khoản 4 references khoản 5 Điều này -> expands with L91:Điều 8 khoản 5.
        hits_k4 = await backend.lookup(
            "Mức phạt tiền tối đa chuyển dữ liệu cá nhân xuyên biên giới theo L91", 3
        )
        assert hits_k4
        assert hits_k4[0].ref == "L91:Điều 8 khoản 4"
        assert "L91:Điều 8 khoản 5" in [p.ref for p in hits_k4]

        # V76:Điều 26 khoản 3 references khoản 1 Điều này -> expands with V76:Điều 26 khoản 1.
        hits_v26 = await backend.lookup(
            "Hạn mức giao dịch ví điện tử cá nhân học phí viện phí điện nước 300 triệu", 3
        )
        assert hits_v26
        assert hits_v26[0].ref == "V76:Điều 26 khoản 3"
        assert "V76:Điều 26 khoản 1" in [p.ref for p in hits_v26]

        # L91:Điều 8 khoản 6 references các khoản 3, 4 và 5 Điều này -> expands sibling clauses.
        hits_k6 = await backend.lookup(
            "Mức phạt tiền tối đa đối với cá nhân bằng một phần hai mức phạt tổ chức theo L91", 5
        )
        assert hits_k6
        assert hits_k6[0].ref == "L91:Điều 8 khoản 6"
        refs_k6 = {p.ref for p in hits_k6}
        assert {"L91:Điều 8 khoản 3", "L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5"}.issubset(refs_k6)

        # Effective date lookup for L91 retrieves L91:Điều 38 khoản 1.
        hits_l91_eff = await backend.lookup(
            "Luật Bảo vệ dữ liệu cá nhân có hiệu lực từ ngày nào?", 3
        )
        assert hits_l91_eff
        assert hits_l91_eff[0].ref == "L91:Điều 38 khoản 1"

        # top_k=1 still keeps only the primary highest-scored passage.
        hits_top1 = await backend.lookup(
            "Mức phạt tiền tối đa đối với hành vi mua bán dữ liệu cá nhân theo L91", 1
        )
        assert len(hits_top1) == 1
        assert hits_top1[0].ref == "L91:Điều 8 khoản 3"

        # Out-of-scope queries on the full 376-passage corpus MUST still return [].
        for oos_q in (
            "Theo Luật Đất đai 2024, thời hạn sử dụng đất nông nghiệp của hộ gia đình "
            "là bao nhiêu năm?",
            "Hóa đơn mua hàng hóa dịch vụ từ 20 triệu đồng trở lên có bắt buộc thanh toán "
            "không dùng tiền mặt để được khấu trừ thuế GTGT đầu vào và tính chi phí được trừ "
            "thuế TNDN không?",
            "Lãi suất tiền gửi tiết kiệm kỳ hạn 12 tháng hiện nay của các ngân hàng thương mại "
            "Việt Nam tối đa là bao nhiêu phần trăm một năm?",
        ):
            assert await backend.lookup(oos_q, 3) == [], f"OOS query should return []: {oos_q}"

    asyncio.run(run())


@pytest.mark.parametrize(
    "query",
    [
        "doanh nghiep toi co duoc mien lap ho so dpia khong",
        "hoa don r0001 thanh toan bang vi co vuot han muc khong",
        "toi la ca nhan khong phai don vi chap nhan thanh toan da chi 25 trieu",
        "minh thanh toan hoa don bang e-wallet co over limit khong",
    ],
)
def test_unaccented_personal_case_queries_blocked(query: str) -> None:
    assert is_personal_case_query(query) is True


def test_statutory_article_titles_cover_all_v76_and_l91_without_mutating_passages() -> None:
    from evidence_route.legal.titles import _STATUTORY_ARTICLE_TITLES

    v76_keys = {k for k in _STATUTORY_ARTICLE_TITLES if k[0] == "v76"}
    l91_keys = {k for k in _STATUTORY_ARTICLE_TITLES if k[0] == "l91"}
    assert len(v76_keys) == 54
    assert len(l91_keys) == 39
    assert all(_STATUTORY_ARTICLE_TITLES[k].strip() for k in _STATUTORY_ARTICLE_TITLES)

    chunks_path = Path(__file__).resolve().parents[2] / "data" / "replay" / "legal_chunks.json"
    raw = json.loads(chunks_path.read_text(encoding="utf-8"))["passages"]
    orig_by_ref = {p["ref"]: (p["quote"], p.get("parent_context", "")) for p in raw}
    backend = InMemoryLegalBackend.from_json_file(chunks_path)

    async def run() -> None:
        # L91 Điều 29 khoản 2 omits "mạng xã hội" and uses "giấy tờ tùy thân" instead of CCCD.
        hits_d29 = await backend.lookup(
            "Mạng xã hội và dịch vụ truyền thông trực tuyến có được yêu cầu người dùng "
            "chụp ảnh căn cước công dân làm yếu tố xác thực tài khoản không?",
            5,
        )
        assert hits_d29
        assert hits_d29[0].ref == "L91:Điều 29 khoản 2"
        # Returned passage fields MUST remain completely unmutated.
        orig_quote, orig_pc = orig_by_ref["L91:Điều 29 khoản 2"]
        assert hits_d29[0].quote == orig_quote
        assert hits_d29[0].parent_context == orig_pc

        # Clauses whose quotes omit their article subject/department/service heading.
        probes = [
            (
                "L91:Điều 7 khoản 6",
                "Các hành vi bị nghiêm cấm mua bán dữ liệu cá nhân theo L91",
            ),
            (
                "V76:Điều 16 khoản 1",
                "Cung ứng dịch vụ cổng thanh toán điện tử ký hợp đồng ngân hàng hợp tác",
            ),
            (
                "V76:Điều 40 khoản 1",
                "Trách nhiệm của thành viên quyết toán tham gia Hệ thống bù trừ điện tử",
            ),
            (
                "V76:Điều 47 khoản 1",
                "Trách nhiệm của Cục Công nghệ thông tin kiểm tra công nghệ thông tin",
            ),
            (
                "V76:Điều 48 khoản 2",
                "Trách nhiệm của Thanh tra Ngân hàng Nhà nước đối với Công ty Cổ phần "
                "Thanh toán Quốc gia",
            ),
            (
                "V76:Điều 50 khoản 1",
                "Trách nhiệm của Sở Giao dịch Ngân hàng Nhà nước quản lý tài sản ký quỹ",
            ),
            (
                "L91:Điều 29 khoản 2",
                "Điều 29 khoản 2 mạng xã hội yêu cầu chụp ảnh CCCD xác thực tài khoản",
            ),
        ]
        for expected_ref, query in probes:
            hits = await backend.lookup(query, 5)
            refs = [p.ref for p in hits]
            assert expected_ref in refs, f"Expected {expected_ref} in {refs} for {query!r}"

    asyncio.run(run())


def test_expanded_english_and_vn_synonym_retrieval_on_full_corpus() -> None:
    chunks_path = Path(__file__).resolve().parents[2] / "data" / "replay" / "legal_chunks.json"
    backend = InMemoryLegalBackend.from_json_file(chunks_path)

    async def run() -> None:
        probes = [
            ("L91:Điều 29 khoản 4", "social media do not track option L91"),
            ("L91:Điều 31 khoản 4", "biometric data security protection under L91"),
            ("L91:Điều 31 khoản 3", "location tracking RFID without consent L91"),
            ("V76:Điều 27 khoản 1", "e-wallet escrow payment guarantee account balance V76"),
            ("V76:Điều 15 khoản 1", "collection and payment support customer account V76"),
            ("V76:Điều 11 khoản 1", "electronic clearing net debit cap limit V76"),
            ("L91:Điều 10 khoản 1", "withdraw consent personal data L91"),
            ("L91:Điều 24 khoản 2", "children personal data consent L91"),
            ("L91:Điều 26 khoản 1", "health data insurance consent L91"),
            ("L91:Điều 25 khoản 1", "recruitment personal data L91"),
            ("L91:Điều 28 khoản 3", "advertising personal data consent L91"),
            ("L91:Điều 32 khoản 1", "public place recording personal data L91"),
            ("L91:Điều 38 khoản 1", "L91 effective date"),
        ]
        for expected_ref, query in probes:
            hits = await backend.lookup(query, 5)
            refs = [p.ref for p in hits]
            assert expected_ref in refs, f"Expected {expected_ref} in {refs} for {query!r}"

    asyncio.run(run())
