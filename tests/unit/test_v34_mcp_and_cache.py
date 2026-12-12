"""Unit tests for v3.4 MCP receipt local_ocr CLI, dynamic MCPToolPool cache, and R12 rules."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client, ClientSession
from mcp import StdioServerParameters as Ssp
from mcp.client.stdio import stdio_client
from PIL import Image

from evidence_route import contracts, orchestrator, receipt, reconciliation, rules
from evidence_route.llm.replay import ReplayStore
from evidence_route.mcp_servers import receipt as mcp_receipt

# fmt: off
_FP, _W, _H = receipt.DEFAULT_PINNED_PPOCR_V5_MODEL.fingerprint, 520, 320
_ENV = (receipt.ENV_RECEIPT_BACKEND_MODE, receipt.ENV_RECEIPT_IMAGES_DIR, "VIRECEIPT_API_URL")
_M = orchestrator.build_default_mcp_pool
def _wpng(p: Path, c: int) -> tuple[bytes, str]:
    Image.new("RGB", (_W, _H), (c, c, c)).save(p, format="PNG")
    return (raw := p.read_bytes()), hashlib.sha256(raw).hexdigest()
def _tr(raw: bytes, tot: str) -> receipt.OcrPageTranscript:
    rows = (("CONG TY SAO VIET",), ("MST:", "0312345678"), ("Ngay:", "15/03/2025"),
        (f"Laptop Pro 1 {tot} {tot}",), ("Tam tinh:", tot), ("VAT:", "0"), ("Tong cong:", tot),
        ("Thanh toan:", "E-Wallet"))
    return receipt.OcrPageTranscript(image_sha256=hashlib.sha256(raw).hexdigest(), image_width=_W,
        image_height=_H, ocr_fingerprint_id=_FP.fingerprint_id, lines=tuple(
        receipt.OcrLineObservation(text=t, bbox=(x := 10 + j * 240, y := 10 + i * 32, x + 210,
        y + 20), polygon=((x, y), (x + 210, y), (x + 210, y + 20), (x, y + 20)), confidence=0.98)
        for i, row in enumerate(rows) for j, t in enumerate(row)))
def _eng(fn: Any) -> Any:
    return type("_E", (), {"fingerprint": _FP,
        "recognize_image": staticmethod(lambda b, *, receipt_id=None: fn(b))})()
def _parse(res: Any) -> contracts.ToolResult:
    assert not res.is_error and isinstance(txt := getattr(res.content[0], "text", None), str)
    return contracts.ToolResult.model_validate_json(txt)
async def _get(p: orchestrator.MCPToolPool, rid: str, run: str) -> contracts.ToolResult:
    return await p.call_tool(role="receipt", agent="receipt", tool="receipt_get",
        args={"receipt_id": rid}, run_id=run, attached_receipt_ids=("r0101",))

def test_r05_dynamic_cache_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R05: modifying/deleting <rid>.png invalidates live, record, and replay-only caches."""
    [monkeypatch.delenv(v, raising=False) for v in _ENV]
    assert _M()._effective_replay_version("receipt", "receipt_get", {"receipt_id": "r0001"}) == "v2"
    (img := tmp_path / "imgs").mkdir()
    (v1, h1), (v2, h2), (v3, _) = (_wpng(p := img / "r0101.png", 10),
        _wpng(tmp_path / "2.png", 60), _wpng(tmp_path / "3.png", 90))
    tots, calls, rd = {h1: "120.000.000", h2: "150.000.000"}, list[str](), list[str]()
    eng = _eng(lambda b: (calls.append(h := hashlib.sha256(b).hexdigest()), _tr(b, tots[h]))[1])
    bk: dict[str, Any] = {"receipt_backend_mode": "local_ocr", "receipt_images_dir": img}
    st = ReplayStore(tmp_path / "rec")
    pool = _M(**bk, receipt_ocr_engine=eng, replay_store=st, record_replay=True)
    orig = (be := pool.invokers["receipt"]._backend).resolve_verified_image_bytes
    monkeypatch.setattr(be, "resolve_verified_image_bytes", lambda x: (rd.append(x), orig(x))[1])
    async def _run() -> None:
        assert (await _get(pool, "r0102", "r0")).warnings == ["RECEIPT_NOT_ATTACHED_TO_REQUEST"]
        assert rd == calls == [] and pool.invokers["receipt"]("receipt_get",
            {"receipt_id": "r0101"}, run_id="r0").warnings == ["receipt_id_not_attached"]
        r1, r2 = await _get(pool, "r0101", "r1"), await _get(pool, "r0101", "r2")
        assert (r1.data["total"], r2.data["total"], len(calls), len(rd)) == (
            120_000_000, 120_000_000, 1, 2) and all(e.run_id == "r2" for e in r2.evidence)
        p.write_bytes(v2)
        r3 = await _get(pool, "r0101", "r3")
        assert (r3.data["total"], len(rd), len(calls), r1.data["image_meta"]["image_sha256"],
            r3.data["image_meta"]["image_sha256"]) == (150_000_000, 3, 2, h1, h2)
        assert len(fs := sorted(st.tools_dir.glob("*.json"))) == 2 and all(
            "ocr_text" not in f.read_text("utf-8") for f in fs)
        lv = _M(**bk, receipt_ocr_engine=eng)
        ro = _M(**bk, receipt_ocr_engine=_eng(lambda _: 1 / 0), replay_store=st, replay_only=True)
        p.write_bytes(v1)
        assert [(await _get(x, "r0101", "h")).data["total"] for x in (lv, ro)] == [120_000_000] * 2
        p.write_bytes(v2)
        assert (await _get(lv, "r0101", "l2")).data["total"] == 150_000_000
        p.write_bytes(v3)
        assert (await _get(ro, "r0101", "ro2")).warnings == ["REPLAY_CACHE_MISS"]
        p.unlink()
        c0, miss = len(calls), ("insufficient", ["receipt_image_not_found"])
        assert [((z := await _get(x, "r0101", "d")).status, z.warnings) for x in (ro, pool, lv)
            ] == [("error", ["REPLAY_CACHE_MISS"]), miss, miss] and len(calls) == c0
    anyio.run(_run)

def _check_r12(rec: contracts.ToolResult) -> None:
    ver0 = f"{receipt.RECEIPT_SOURCE_VERSION}:ocr-{_FP.fingerprint_id[:12]}"
    assert all((e.source_ref, e.source_version, e.quote) == ("receipt:r0101", ver0, None)
        for e in rec.evidence)
    async def _aux() -> tuple[contracts.ToolResult, contracts.ToolResult]:
        c = _M().call_tool
        return (await c(role="bi", agent="bi", tool="aggregate_metric", run_id="r12",
            args={"metric_id": "Revenue", "start": "2025-01-01", "end": "2026-01-01",
            "filters": {"Channel": ["EWallet"]}}), await c(role="legal", agent="legal",
            tool="legal_lookup", run_id="r12",
            args={"query": "V76 Điều 26 khoản 1 hạn mức ví điện tử", "top_k": 3}))
    bi, leg = anyio.run(_aux)
    rt = rules.evaluate_receipt_to_segment_revenue_ratio(run_id="r12", receipt_result=rec,
        bi_result=bi)
    ew = rules.evaluate_ewallet_monthly_limit(run_id="r12", receipt_result=rec, legal_result=leg,
        premises={"is_merchant_exempt": False, "monthly_prior_spend_vnd": 0})
    assert rt.status == ew.status == "ok" and isinstance(rt.calc_evidence[0].value, Decimal)
    assert any(ev.value == Decimal("20000000") for ev in ew.calc_evidence) and all(
        "EV_REC_r0101_total" in o.derived_claims[0].evidence_ids for o in (rt, ew))
    cl = rules.build_grounded_response_claims(run_id="r12", tool_results=(trs := [rec, bi, leg]),
        rule_outcomes=[rt, ew])
    evp = [*rec.evidence, *bi.evidence, *leg.evidence, *rt.calc_evidence, *ew.calc_evidence]
    fin, ver = orchestrator.verify_and_finalize(run_id="r12", trace_id="t12", claims=cl,
        evidence_pool=evp, tool_results=trs)
    assert (fin.status == "answered" and any(c.kind == "derived" for c in fin.claims)
        and any(ev.evidence_id == "EV_REC_r0101_total" for ev in ver))
    assert (s := reconciliation.extract_receipt_recon_snapshot(rec)) is not None and (s.receipt_id,
        s.total_vnd, s.payment_method, s.issued_date, s.total_evidence_id) == (
        "r0101", Decimal("120000000"), "e_wallet", "2025-03-15", "EV_REC_r0101_total")

def test_r06_f11_mcp_and_r12_downstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R06, F11, R12: fail-closed stdio/in-proc, verify_receipt seam, and downstream rules."""
    [monkeypatch.delenv(v, raising=False) for v in _ENV]
    (img := tmp_path / "m").mkdir()
    _wpng(img / "r0101.png", 25)
    url, calls, rv = "http://secret-canary.local:9/k", list[str](), mcp_receipt.verify_receipt
    bld, mp, eng = mcp_receipt.build_receipt_server, monkeypatch, _eng(
        lambda b: _tr(b, "120.000.000"))
    for kw, eu in (({}, url), ({"live_api_url": url}, ""), ({"live_image_enabled": True}, "")):
        mp.setenv("VIRECEIPT_API_URL", eu) if eu else mp.delenv("VIRECEIPT_API_URL", raising=False)
        with pytest.raises(ValueError, match="local_ocr"):
            bld(backend_mode="local_ocr", **dict[str, Any](kw))
    mp.setattr(mcp_receipt, "verify_receipt",
        lambda p, ocr_text=None: (calls.append("ok"), rv(p, ocr_text=ocr_text))[1])
    e, lo = {k: v for k, v in os.environ.items() if k not in _ENV}, ["--backend-mode", "local_ocr"]
    mod = [sys.executable, "-m", "evidence_route.mcp_servers.receipt"]
    for a, x, rc0 in ((["--help"], {}, 0), ([*lo, "--live-image-enabled"], {}, 2),
        (lo, {"VIRECEIPT_API_URL": url}, 2), ([*lo, "--live-api-url", url], {}, 2)):
        pr = subprocess.run([*mod, *a], capture_output=True, text=True, timeout=30, env={**e, **x})
        assert pr.returncode == rc0 and "secret-canary" not in pr.stderr + pr.stdout
        assert (all(f in pr.stdout for f in ("--backend-mode", "--images-dir", "--ocr-model-dir"))
            if rc0 == 0 else "RECEIPT_SERVER_CONFIG_ERROR" in pr.stderr)
    async def _mcp() -> contracts.ToolResult:
        bm: dict[str, Any] = {"backend_mode": "local_ocr", "images_dir": img}
        err = ("error", ["receipt_id_not_attached"])
        async with (Client(bld(**bm, ocr_engine=_eng(lambda _: 1 / 0))) as c1,
            Client(bld(**bm, allowed_receipt_ids={"r0101"}, ocr_engine=eng)) as c2):
            rc = _parse(await c1.call_tool("receipt_get", {"receipt_id": "r0101"}))
            dn = _parse(await c2.call_tool("receipt_get", {"receipt_id": "r0102"}))
            ok = _parse(await c2.call_tool("receipt_get", {"receipt_id": "r0101", "run_id": "r12"}))
            assert (rc.status, rc.warnings) == (dn.status, dn.warnings) == err
            assert ok.status == "ok" and ok.data["total"] == 120_000_000 and calls == ["ok"]
        ps = Ssp(command=sys.executable, env=e, args=[*mod[1:], *lo, "--images-dir", str(img)])
        async with stdio_client(ps) as (rs, ws), ClientSession(rs, ws) as ses:
            await ses.initialize()
            sr = _parse(await ses.call_tool("receipt_get", {"receipt_id": "r0101"}))
            assert [t.name for t in (await ses.list_tools()).tools] == ["receipt_get"]
            assert (sr.status, sr.warnings, sr.evidence) == (*err, [])
        return ok
    _check_r12(anyio.run(_mcp))
# fmt: on
