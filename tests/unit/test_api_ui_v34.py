"""Unit & contract tests for v3.4 Trace UI /crop preview and B35 e-wallet waterfall."""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from evidence_route import receipt as _rc
from evidence_route.api.app import create_app
from evidence_route.approval import ApprovalPolicy
from evidence_route.orchestrator.runtime import build_default_mcp_pool

_FP = _rc.DEFAULT_PINNED_PPOCR_V5_MODEL.fingerprint
_LOCAL_CFG = _rc.ReceiptOcrConfig(backend_mode="local_ocr")
_ENV_CLEAR = (_rc.ENV_RECEIPT_BACKEND_MODE, _rc.ENV_RECEIPT_IMAGES_DIR, "VIRECEIPT_API_URL")
_POLY = ((264, 340), (480, 342), (476, 362), (260, 360))


def _make_ocr_app(tmp_path: Path, mp: pytest.MonkeyPatch, rid: str, tot: str) -> Any:
    for key in _ENV_CLEAR:
        mp.delenv(key, raising=False)
    img_dir, pre = tmp_path / f"imgs_{rid}", tmp_path / f"pre_{rid}"
    img_dir.mkdir()
    pre.mkdir()
    img, buf = Image.new("RGB", (640, 480), (255, 255, 255)), io.BytesIO()
    ImageDraw.Draw(img).polygon(list(_POLY), fill=(20, 22, 26))
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    (img_dir / f"{rid}.png").write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    rows: list[tuple[str, tuple[int, int, int, int], Any]] = [
        ("Công ty Minh Khang", (20, 20, 560, 44), None), ("MST:", (20, 60, 120, 82), None),
        ("0312345678", (260, 60, 450, 82), None), ("Ngày:", (20, 100, 120, 122), None),
        ("15/03/2026", (260, 100, 420, 122), None), ("Phương thức:", (20, 140, 200, 162), None),
        ("Chuyển khoản", (260, 140, 460, 162), None),
        (f"Thiết bị văn phòng 1 {tot} {tot}", (20, 200, 580, 224), None),
        ("Tạm tính:", (20, 260, 180, 282), None), (f"{tot} VND", (260, 260, 480, 282), None),
        ("Thuế GTGT:", (20, 300, 180, 322), None), ("0 VND", (260, 300, 360, 322), None),
        ("Tổng cộng:", (20, 340, 180, 362), None), (f"{tot} VND", (260, 340, 480, 362), _POLY),
    ]  # fmt: skip
    lines = tuple(_rc.OcrLineObservation(
        text=t, bbox=b, confidence=0.98,
        polygon=p or ((b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])),
    ) for t, b, p in rows)  # fmt: skip
    page = _rc.OcrPageTranscript(
        image_sha256=sha, image_width=640, image_height=480,
        ocr_fingerprint_id=_FP.fingerprint_id, lines=lines,
    )  # fmt: skip
    j_raw = (json.dumps(page.model_dump(mode="json"), sort_keys=True) + "\n").encode("utf-8")
    meta = {
        "schema_version": "v3.4", "fingerprint": _FP.model_dump(mode="json"), "image_count": 1,
        "transcripts_jsonl_sha256": hashlib.sha256(j_raw).hexdigest(),
        "image_hashes_sha256": hashlib.sha256(sha.encode("utf-8")).hexdigest(),
    }  # fmt: skip
    jp, mp_file = pre / "ocr.jsonl", pre / "ocr.meta.json"
    jp.write_bytes(j_raw)
    mp_file.write_bytes((json.dumps(meta, sort_keys=True) + "\n").encode("utf-8"))
    eng = _rc.PrecomputedOcrEngine.from_files(jp, mp_file, config=_LOCAL_CFG)
    pool = build_default_mcp_pool(
        mode="offline", receipt_backend_mode="local_ocr",
        receipt_images_dir=img_dir, receipt_ocr_engine=eng,
    )  # fmt: skip
    return create_app(
        mode="offline", mcp_pool=pool, approval_policy=ApprovalPolicy.standard(),
        receipt_images_dir=img_dir, receipt_ocr_config=_LOCAL_CFG,
    )  # fmt: skip


def test_index_html_v34_crop_and_b35_waterfall_contracts() -> None:
    with TestClient(create_app(mode="offline")) as client:
        res = client.get("/")
    assert res.status_code == 200 and "text/html" in res.headers["content-type"]
    csp = res.headers["content-security-policy"]
    assert "img-src 'self' data:" in csp and "blob:" not in csp
    html = res.text
    tokens = (
        'role="dialog"', "encodeURIComponent(tid)", "encodeURIComponent(eid)", "/crop",
        'cache: "no-store"', "new FileReader()", "readAsDataURL", "data:image/png",
        "state.cropReqSeq", "field_regions", "#F3F4F6", "HTTP 409", "HTTP 404",
        "extractEwalletWaterfallData", "monthly_prior_spend_vnd", "cumulative_vnd",
        "limit_vnd", "EV_CALC_",
    )  # fmt: skip
    assert all(tok in html for tok in tokens)
    m_open = re.search(
        r"(?m)^(?P<ind>[ \t]*)async function openCropModal\b.*?\n(?P=ind)\}", html, re.DOTALL
    )
    assert m_open is not None
    open_crop = m_open.group(0)
    assert "URL.createObjectURL" not in open_crop and "URL.createObjectURL" not in html
    assert "URL.revokeObjectURL" not in html
    crop_tokens = (
        "new FileReader()", "reader.readAsDataURL(blob)", "data:image/png",
        "seq !== state.cropReqSeq", "seq === state.cropReqSeq", "reader.onerror",
    )  # fmt: skip
    assert all(tok in open_crop for tok in crop_tokens)
    m_key = re.search(
        r'(?m)^(?P<ind>[ \t]*)document\.addEventListener\("keydown".*?\n(?P=ind)\}\);',
        html,
        re.DOTALL,
    )
    assert m_key is not None
    key_tokens = (
        '"Escape"', "closeCropModal()", '"Tab"', "e.shiftKey",
        "el.cropModal.querySelectorAll", "e.preventDefault()",
    )  # fmt: skip
    assert all(tok in m_key.group(0) for tok in key_tokens)
    assert all(s not in html for s in ("innerHTML", "outerHTML", "insertAdjacentHTML"))
    assert "document.write" not in html and re.search(r"\binnerHTML\s*=", html) is None


def test_b35_ewallet_presets_expose_structured_calc_evidence() -> None:
    with TestClient(create_app(mode="offline")) as client:
        presets = {p["category"]: p for p in client.get("/v1/demo/presets").json()["presets"]}
        for cat in ("flagship_120m_answered", "injection"):
            p = presets[cat]
            req = {"query": p["query"], "attached_receipt_ids": p["attached_receipt_ids"]}
            body = client.post("/v1/query", json=req).json()
            assert body["response"]["status"] == "answered" and body["field_regions"] == {}
            evs = [(e["evidence_id"], e["value"], str(e["quote"])) for e in body["evidence"]]
            assert any(k.startswith("EV_CALC_ewallet_cum_") and v for k, v, _ in evs)
            assert any("_verdict_" in k and "cap=100000000 VND" in q for k, _, q in evs)
            assert any("_premises_" in k and "monthly_prior_spend_vnd=" in q for k, _, q in evs)


def test_local_ocr_query_trace_field_regions_and_crop_png_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(_make_ocr_app(tmp_path, monkeypatch, "r0101", "48.000.000")) as client:
        req = {"query": "Trích xuất tổng tiền, ngày r0101.", "attached_receipt_ids": ["r0101"]}
        q_body = client.post("/v1/query", json=req).json()
        tid, regions = q_body["trace_id"], q_body["field_regions"]
        assert q_body["response"]["status"] == "answered" and "EV_REC_r0101_total" in regions
        trace = client.get(f"/v1/traces/{tid}")
        assert trace.status_code == 200 and trace.json()["field_regions"] == regions
        for eid, reg in regions.items():
            assert {"bbox", "confidence", "image_sha256", "evidence_id"} <= set(reg)
            crop = client.get(f"/v1/traces/{tid}/evidence/{eid}/crop")
            assert crop.status_code == 200 and crop.headers["content-type"] == "image/png"
            assert crop.headers["cache-control"] == "no-store"
            assert crop.content.startswith(b"\x89PNG\r\n\x1a\n")
        assert client.get(f"/v1/traces/{tid}/evidence/EV_REC_r0101_unknown/crop").status_code == 404

    with TestClient(_make_ocr_app(tmp_path, monkeypatch, "r0102", "120.000.000")) as client:
        req2 = {"query": "Trích xuất tổng tiền r0102.", "attached_receipt_ids": ["r0102"]}
        pq = client.post("/v1/query", json=req2).json()
        assert pq["response"]["status"] == "pending_approval" and pq["field_regions"] == {}
        c409 = client.get(f"/v1/traces/{pq['trace_id']}/evidence/EV_REC_r0102_total/crop")
        assert c409.status_code == 409
