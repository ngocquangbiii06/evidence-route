"""Unit tests for v3.4 MCP receipt local_ocr CLI, dynamic MCPToolPool cache, and R12 rules."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import threading
import time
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
from evidence_route.llm.replay import ReplayStore, compute_replay_key
from evidence_route.mcp_servers import receipt as mcp_receipt
from evidence_route.receipt.ocr_pipeline import (
    close_call_stage_scope,
    current_call_stage,
    open_call_stage_scope,
)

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
async def _get(p: orchestrator.MCPToolPool, rid: str, run: str, *,
    att: tuple[str, ...] = ("r0101",), timeout_ms: int | None = None) -> contracts.ToolResult:
    return await p.call_tool(role="receipt", agent="receipt", tool="receipt_get",
        args={"receipt_id": rid}, run_id=run, attached_receipt_ids=att, timeout_ms=timeout_ms)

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
        assert rd == calls == [] and (await pool.invokers["receipt"]("receipt_get",
            {"receipt_id": "r0101"}, run_id="r0")).warnings == ["receipt_id_not_attached"]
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


def test_a03_isolated_concurrent_staging_and_exception_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A03: concurrent hit/miss calls on same receipt_id are isolated; exceptions leave 0 stale."""
    [monkeypatch.delenv(v, raising=False) for v in _ENV]
    (img := tmp_path / "a03").mkdir()
    (v1, h1), (v2, h2) = _wpng(p := img / "r0101.png", 12), _wpng(tmp_path / "b.png", 64)
    tots, b_in = {h1: "120.000.000", h2: "150.000.000"}, threading.Event()
    a_done, st = threading.Event(), ReplayStore(tmp_path / "rep_a03")
    def _rec(b: bytes) -> receipt.OcrPageTranscript:
        if (h := hashlib.sha256(b).hexdigest()) == h2:
            b_in.set()
            assert a_done.wait(timeout=2.0)
        return _tr(b, tots[h])
    bk: dict[str, Any] = {"receipt_backend_mode": "local_ocr", "receipt_images_dir": img}
    pool = _M(**bk, receipt_ocr_engine=_eng(_rec), replay_store=st, record_replay=True)
    async def _run() -> None:
        assert (await _get(pool, "r0101", "seed")).data["total"] == 120_000_000
        p.write_bytes(v2)
        res, ev, a1 = dict[str, contracts.ToolResult](), anyio.Event, ("r0101",)
        a_st, b_st, a_cl = ev(), ev(), ev()
        async def _ca() -> None:
            assert await anyio.to_thread.run_sync(b_in.wait, 2.0)
            p.write_bytes(v1)
            res["a"] = await _get(pool, "r0101", "ra")
            a_done.set()
        async def _cb() -> None:
            res["b"] = await _get(pool, "r0101", "rb")
        async with anyio.create_task_group() as tg:
            tg.start_soon(_cb)
            tg.start_soon(_ca)
        inv, arg = pool.invokers["receipt"], {"receipt_id": "r0101"}
        async def _inter(is_b: bool) -> None:
            if is_b:
                await a_st.wait()
            tok = open_call_stage_scope()
            try:
                p.write_bytes(v2 if is_b else v1)
                assert inv.cache_key_for_call("receipt_get", arg, attached_receipt_ids=a1).endswith(
                    f":{h2 if is_b else h1}")
                (b_st if is_b else a_st).set()
                await (a_cl if is_b else b_st).wait()
                if is_b:
                    p.unlink()
                    res["ib"] = await inv("receipt_get", arg, run_id="ib", attached_receipt_ids=a1)
            finally:
                close_call_stage_scope(tok)
                if not is_b:
                    a_cl.set()
        async with anyio.create_task_group() as tg2:
            tg2.start_soon(_inter, False)
            tg2.start_soon(_inter, True)
        got = {k: (r.data["total"], r.data["image_meta"]["image_sha256"]) for k, r in res.items()}
        assert got == {"a": (120_000_000, h1), "b": (150_000_000, h2), "ib": (150_000_000, h2)}
        ro = _M(**bk, receipt_ocr_engine=_eng(lambda _: 1 / 0), replay_store=st, replay_only=True)
        p.write_bytes(v2)
        assert (await _get(ro, "r0101", "ro_b")).data["total"] == 150_000_000
        with monkeypatch.context() as mp:
            p.write_bytes(v1)
            mp.setattr(st, "get_tool", lambda *_a, **_k: 1 / 0)
            with pytest.raises(ZeroDivisionError):
                await _get(pool, "r0101", "boom")
        p.write_bytes(v2)
        assert current_call_stage() is None and (await _get(pool, "r0101", "ok")).data["total"] == (
            150_000_000)
    anyio.run(_run)


def test_a04_external_stdio_local_ocr_bypasses_v2_replay_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A04: external local_ocr StdioServerParameters never hits or pollutes static v2 cache."""
    [monkeypatch.delenv(v, raising=False) for v in _ENV]
    (img := tmp_path / "a04").mkdir()
    st, env = ReplayStore(tmp_path / "a4"), {k: v for k, v in os.environ.items() if k not in _ENV}
    st.put_tool(compute_replay_key("tool", "receipt.receipt_get", {"receipt_id": "r0001"},
        version="v2"), contracts.ToolResult(status="ok", evidence=[],
        data={"receipt_id": "r0001", "total": 120_000_000}, warnings=[]))
    mod, em = ["-m", "evidence_route.mcp_servers.receipt"], receipt.ENV_RECEIPT_BACKEND_MODE
    cases = ((["--backend-mode", "local_ocr"], env, False, ("error", ["receipt_id_not_attached"])),
        (["--backend-mode=local_ocr"], env, True, ("error", ["REPLAY_CACHE_MISS"])),
        ([], {**env, em: "local_ocr"}, True, ("error", ["REPLAY_CACHE_MISS"])),
        (["--backend-mode", "local_ocr", "--allowed-receipt-ids", "r0001"], env, False,
         ("insufficient", ["receipt_image_not_found"])))
    async def _run() -> None:
        for ex, emap, ro, exp in cases:
            ssp = Ssp(command=sys.executable, env=emap, args=[*mod, *ex, "--images-dir", str(img)])
            p = orchestrator.MCPToolPool(servers={"receipt": ssp}, replay_store=st,
                replay_only=ro, record_replay=not ro)
            assert ((r := await _get(p, "r0001", "a04", att=("r0001",))).status, r.warnings) == exp
        assert len(list(st.tools_dir.glob("*.json"))) == 1
    anyio.run(_run)


def test_receipt_server_case_sensitive_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    key = receipt.ENV_RECEIPT_BACKEND_MODE
    env = {key.lower(): " local_ocr "}
    monkeypatch.setattr(os, "environ", env)
    async def _run() -> None:
        async with Client(mcp_receipt.build_receipt_server()) as client:
            r = _parse(await client.call_tool("receipt_get", {"receipt_id": "r0001"}))
            assert (r.status, r.warnings) == ("error", ["receipt_id_not_attached"])
    anyio.run(_run)
    env[key] = "fixture_json"
    with pytest.raises(ValueError):
        mcp_receipt.build_receipt_server()


def test_a04_abbrev_cli_and_case_insensitive_env_bypass_v2_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A04-R2: reject --backend abbrev in receipt CLI; bypass v2 replay for abbrev/case env."""
    [monkeypatch.delenv(v, raising=False) for v in _ENV]
    (img := tmp_path / "a04r2").mkdir()
    st, env = ReplayStore(tmp_path / "a4r2"), {k: v for k, v in os.environ.items() if k not in _ENV}
    st.put_tool(compute_replay_key("tool", "receipt.receipt_get", {"receipt_id": "r0001"},
        version="v2"), contracts.ToolResult(status="ok", evidence=[],
        data={"receipt_id": "r0001", "total": 120_000_000}, warnings=[]))
    mod, em = ["-m", "evidence_route.mcp_servers.receipt"], receipt.ENV_RECEIPT_BACKEND_MODE
    for bad in (["--backend", "local_ocr"], ["--backend=local_ocr"]):
        pr = subprocess.run([sys.executable, *mod, *bad], capture_output=True, text=True,
            timeout=30, env=env)
        assert pr.returncode == 2 and pr.stderr.strip() == "error: code=INVALID_CLI_ARGS"
        assert "local_ocr" not in pr.stderr + pr.stdout
    miss = ("error", ["REPLAY_CACHE_MISS"])
    cases: tuple[tuple[list[str], dict[str, str] | None, bool, tuple[str, list[str]]], ...] = (
        (["--backend", "local_ocr"], env, True, miss),
        (["--backend=local_ocr"], env, True, miss),
        (["--backend=local_ocr"], env, False, ("error", ["TOOL_INVOCATION_ERROR"])),
        ([], {**env, em.lower(): "local_ocr"}, True, miss),
        ([], {**env, em.lower(): "local_ocr"}, False, ("error", ["receipt_id_not_attached"])),
        ([], {**env, em: "fixture_json", em.lower(): "local_ocr"}, True, miss),
        (["--backend-mode", "fixture_json"], {**env, em.lower(): "local_ocr"}, True, ("ok", [])),
    )
    async def _run() -> None:
        for ex, emap, ro, exp in cases:
            ssp = Ssp(command=sys.executable, env=emap, args=[*mod, *ex, "--images-dir", str(img)])
            p = orchestrator.MCPToolPool(servers={"receipt": ssp}, replay_store=st,
                replay_only=ro, record_replay=not ro)
            assert ((r := await _get(p, "r0001", "a4", att=("r0001",))).status, r.warnings) == exp
        monkeypatch.setenv(em, "local_ocr")
        ssp_i = Ssp(command=sys.executable, env=None, args=[*mod, "--images-dir", str(img)])
        pi = orchestrator.MCPToolPool(servers={"receipt": ssp_i}, replay_store=st, replay_only=True)
        assert ((r := await _get(pi, "r0001", "a4i", att=("r0001",))).status, r.warnings) == miss
        assert len(list(st.tools_dir.glob("*.json"))) == 1
    anyio.run(_run)


def test_a05_a06_a07_a08_config_descriptor_timeout_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A05 config/cache isolation, A06 fail-closed descriptor, A07 timeout, A08 non-leaking CLI."""
    [monkeypatch.delenv(v, raising=False) for v in _ENV]
    (img := tmp_path / "a567").mkdir()
    (_, h1), (v2, h2) = _wpng(p := img / "r0101.png", 15), _wpng(tmp_path / "v2.png", 75)
    tots, calls, Cfg = {h1: "120.000.000", h2: "150.000.000"}, list[str](), receipt.ReceiptOcrConfig
    eng = _eng(lambda b: (calls.append(h := hashlib.sha256(b).hexdigest()), _tr(b, tots[h]))[1])
    c_lo, c_hi = Cfg(backend_mode="local_ocr"), Cfg(
        backend_mode="local_ocr", min_numeric_confidence=0.95)
    for kw in ({"receipt_backend_mode": "fixture_json", "receipt_ocr_config": c_lo},
               {"receipt_backend_mode": "local_ocr", "receipt_ocr_config": Cfg()}):
        with pytest.raises(ValueError, match="Conflicting"):
            _M(**kw)
    st, arg = ReplayStore(tmp_path / "rep_a05"), {"receipt_id": "r0101"}
    kw0: dict[str, Any] = {"receipt_images_dir": img, "receipt_ocr_engine": eng, "replay_store": st,
        "record_replay": True}
    p_def, p_cfg = _M(receipt_backend_mode="local_ocr", **kw0), _M(receipt_ocr_config=c_lo, **kw0)
    p_alt, reads = _M(receipt_ocr_config=c_hi, **kw0), list[str]()
    inv = p_def.invokers["receipt"]
    be, rd0, ck = inv._backend, inv._backend.resolve_verified_image_bytes, inv.cache_key_for_call
    monkeypatch.setattr(be, "resolve_verified_image_bytes", lambda x: (reads.append(x), rd0(x))[1])
    assert ck("receipt_get", arg).endswith(":missing") and ck("receipt_get", arg,
        attached_receipt_ids="r0101").endswith(":missing")  # type: ignore[arg-type]
    assert reads == [] and ck("receipt_get", arg, attached_receipt_ids=("r0101",)).endswith(
        f":{h1}") and reads == ["r0101"]
    p.write_bytes(v2)
    async def _run() -> None:
        r2 = await _get(p_def, "r0101", "a06_v2")
        assert (r2.data["total"], r2.data["image_meta"]["image_sha256"]) == (150_000_000, h2)
        assert (await _get(p_cfg, "r0101", "a5h")).data["total"] == 150_000_000 and len(calls) == 1
        assert (await _get(p_alt, "r0101", "a5a")).data["total"] == 150_000_000 and len(calls) == 2
        assert len(list(st.tools_dir.glob("*.json"))) == 2
        slow = _M(receipt_backend_mode="local_ocr", receipt_images_dir=img,
            receipt_ocr_engine=_eng(lambda b: (time.sleep(0.12), _tr(b, "150.000.000"))[1]))
        t0, rt = time.perf_counter(), await _get(slow, "r0101", "a07", timeout_ms=5)
        assert (rt.status, rt.warnings) == ("error", ["TOOL_TIMEOUT"])
        assert time.perf_counter() - t0 < 0.08 and current_call_stage() is None
    anyio.run(_run)
    env, mod = {k: v for k, v in os.environ.items() if k not in _ENV}, [
        sys.executable, "-m", "evidence_route.mcp_servers.receipt"]
    assert subprocess.run([*mod, "--help"], capture_output=True, text=True, timeout=30,
        env=env).returncode == 0
    for bad, mk in ((["--backend-mode", "SECRET_A08_MODE"], "SECRET_A08_MODE"),
        (["--bogus-flag", "/vault/SECRET_A08_PATH"], "SECRET_A08_PATH"),
        (["SECRET_A08_EXTRA_POS"], "SECRET_A08_EXTRA_POS")):
        pr = subprocess.run([*mod, *bad], capture_output=True, text=True, timeout=30, env=env)
        assert pr.returncode == 2 and pr.stderr.strip() == "error: code=INVALID_CLI_ARGS"
        assert mk not in pr.stderr + pr.stdout
# fmt: on
