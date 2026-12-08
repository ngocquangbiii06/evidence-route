"""Unit tests for the G1 offline golden harness (scripts/golden_check.py)."""

from __future__ import annotations

import copy
import importlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import pydantic
import pytest
from pydantic import Field

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> Any:
    scripts = str(_ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return importlib.import_module(name)


common = _load("_golden_common")
gc = _load("golden_check")

SECRET = "SECRET_QUERY_TEXT_do_not_leak"


def _record(case_id: str, variant: str = "M_v2") -> dict[str, Any]:
    run_id = f"golden_{variant}_{case_id}"
    return {
        "run_id": run_id,
        "trace_id": f"trace_{variant}_{case_id}",
        "response": {
            "status": "answered",
            "reason_code": "ok",
            "clarification_question": None,
            "claims": [
                {"text": f"{SECRET} one", "evidence_ids": ["EV_A", "EV_B"]},
                {"text": "claim two", "evidence_ids": ["EV_B"]},
            ],
        },
        "evidence": [
            {"evidence_id": "EV_A", "run_id": run_id, "value": {"decimal": "10"}, "quote": "qa"},
            {"evidence_id": "EV_B", "run_id": run_id, "value": "x", "quote": "qb"},
        ],
        "plan": None,
        "states_visited": ["route", "delegate", "verify", "respond"],
        "trace": [
            {"step": 1, "agent": None, "tool": None, "status": "routed"},
            {"step": 2, "agent": "bi", "tool": "bi_query", "status": "ok"},
        ],
        "dispatched_calls": [
            {"agent": "bi", "tool": "bi_query", "args": {"year": 2025}, "status": "ok"},
            {"agent": "legal", "tool": "legal_lookup", "args": {"top_k": 3}, "status": "ok"},
        ],
        "policy_decisions": [{"decision": {"action": "answer", "reason_code": "ok"}}],
        "guard_verdicts": [{"point": "check_output_safety", "result": [{"decision": "allow"}]}],
    }


def _fresh(dataset: str, n: int = 2) -> dict[str, dict[str, Any]]:
    ids = [f"{dataset}_{i:03d}" for i in range(1, n + 1)]
    return {v: {cid: _record(cid, v) for cid in ids} for v in common.VARIANTS}


def _mutations() -> dict[str, Callable[[dict[str, Any]], None]]:
    first = "dev_001"

    def rec(d: dict[str, Any]) -> dict[str, Any]:
        return d["M_v2"][first]

    def swap(lst: list[Any]) -> None:
        lst[0], lst[1] = lst[1], lst[0]

    return {
        "args": lambda d: rec(d)["dispatched_calls"][0]["args"].update(year=2024),
        "ev_value": lambda d: rec(d)["evidence"][1].update(value="y"),
        "ev_quote": lambda d: rec(d)["evidence"][0].update(quote="other"),
        "ev_run_id": lambda d: rec(d)["evidence"][0].update(run_id="run_other"),
        "reason_code": lambda d: rec(d)["response"].update(reason_code="changed"),
        "policy": lambda d: rec(d)["policy_decisions"][0]["decision"].update(action="abstain"),
        "claims_order": lambda d: swap(rec(d)["response"]["claims"]),
        "claim_ev_order": lambda d: swap(rec(d)["response"]["claims"][0]["evidence_ids"]),
        "trace_order": lambda d: swap(rec(d)["trace"]),
        "calls_order": lambda d: swap(rec(d)["dispatched_calls"]),
        "evidence_order": lambda d: swap(rec(d)["evidence"]),
        "states_order": lambda d: swap(rec(d)["states_visited"]),
        "missing_case": lambda d: d["K_v2"].pop(first),
    }


def _write_golden(tmp: Path, dataset: str = "dev") -> Path:
    fresh = _fresh(dataset)
    tmp.mkdir(parents=True, exist_ok=True)
    gc.write_dataset(dataset, fresh, tmp)
    return tmp


def _collect_from(fresh_by_dataset: dict[str, Any]) -> Callable[[str], Any]:
    return lambda name: copy.deepcopy(fresh_by_dataset[name])


# --- canonicalizer ---------------------------------------------------------------------------


def test_frozenset_sorted_regardless_of_insertion_order() -> None:
    a = common.canon(frozenset(["receipt", "legal", "bi"]))
    b = common.canon(frozenset(["bi", "receipt", "legal"]))
    assert a == b == ["bi", "legal", "receipt"]


def test_list_and_tuple_order_is_preserved() -> None:
    assert common.canon(["b", "a"]) == ["b", "a"]
    assert common.canon(("b", "a")) == ["b", "a"]
    assert common.dump_bytes(["a", "b"]) != common.dump_bytes(["b", "a"])


def test_decimal_is_tagged_and_normalized() -> None:
    assert common.canon(Decimal("1000.50")) == {"decimal": "1000.5"}
    assert common.canon(Decimal("1E+6")) == {"decimal": "1000000"}
    assert common.canon("1000000") == "1000000"


def test_model_with_frozenset_fields_is_hash_seed_invariant() -> None:
    code = (
        "import sys, json; sys.path.insert(0, 'scripts');"
        "import _golden_common as c;"
        "from evidence_route.contracts import GuardVerdict;"
        "v = GuardVerdict(allowed_agents=frozenset(['receipt','legal','bi']));"
        "sys.stdout.write(c.dump_bytes(c.canon(v)).decode('utf-8'))"
    )
    outputs: list[str] = []
    for seed in ("1", "42", "7"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": f"src{os.pathsep}."}
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=_ROOT,
            env=env,
            check=True,
        )
        outputs.append(proc.stdout)
    assert len(set(outputs)) == 1
    assert '"bi"' in outputs[0]


# --- byte format -----------------------------------------------------------------------------


def test_dump_bytes_is_utf8_lf_without_bom() -> None:
    data = common.dump_bytes({"k": "Hóa đơn"})
    assert not data.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in data
    assert data.endswith(b"}\n")
    assert "Hóa đơn".encode() in data


@pytest.mark.parametrize(
    "payload",
    [
        b"\xef\xbb\xbf{}\n",
        b"{\r\n}\n",
        b'{"p": "D:\\\\work\\\\x"}\n',
        b'{"p": "C:/Users/x"}\n',
        b'{"p": "a\\\\b"}\n',
    ],
)
def test_format_violations_detected(payload: bytes) -> None:
    assert common.find_format_violations(payload)


def test_format_violations_clean() -> None:
    assert common.find_format_violations(common.dump_bytes({"a": "http://x/y"})) == []


# --- verification of full goldens ------------------------------------------------------------


def test_verify_passes_on_untouched_golden(tmp_path: Path) -> None:
    gdir = _write_golden(tmp_path / "g")
    assert gc.verify_dataset("dev", _fresh("dev"), gdir) == []


@pytest.mark.parametrize("name", sorted(_mutations()))
def test_mutated_fresh_output_fails_verification(tmp_path: Path, name: str) -> None:
    gdir = _write_golden(tmp_path / "g")
    mutated = _fresh("dev")
    _mutations()[name](mutated)
    assert gc.verify_dataset("dev", mutated, gdir)


@pytest.mark.parametrize("name", ["bom", "crlf"])
def test_tampered_golden_bytes_fail_verification(tmp_path: Path, name: str) -> None:
    gdir = _write_golden(tmp_path / "g")
    path = gdir / "dev.json"
    raw = path.read_bytes()
    path.write_bytes(b"\xef\xbb\xbf" + raw if name == "bom" else raw.replace(b"\n", b"\r\n"))
    assert gc.verify_dataset("dev", _fresh("dev"), gdir)


def test_missing_golden_file_fails(tmp_path: Path) -> None:
    assert gc.verify_dataset("dev", _fresh("dev"), tmp_path)


def test_main_exit_codes_with_fake_collector(tmp_path: Path) -> None:
    data = {n: _fresh(n) for n in gc.DATASETS}
    gdir = str(tmp_path / "g")
    args = ["--golden-dir", gdir]
    assert gc.main(["--write", *args], collect=_collect_from(data)) == 0
    assert gc.main(["--verify", *args], collect=_collect_from(data)) == 0
    _mutations()["reason_code"](data["dev"])
    assert gc.main(["--verify", *args], collect=_collect_from(data)) == 1
    only = ["--datasets", "dev_tune"]
    assert gc.main(["--verify", *args, *only], collect=_collect_from(data)) == 0


# --- dev_check is hash-only ------------------------------------------------------------------


def test_dev_check_manifest_contains_only_digests(tmp_path: Path) -> None:
    gdir = tmp_path / "g"
    gdir.mkdir()
    gc.write_dataset("dev_check", _fresh("dev_check"), gdir)
    text = (gdir / "dev_check.sha256.json").read_text(encoding="utf-8")
    manifest = json.loads(text)
    assert SECRET not in text
    assert "claim two" not in text
    assert set(manifest["digests"]) == set(common.VARIANTS)
    digest = manifest["digests"]["M_v2"][gc.blind_key("dev_check", "dev_check_001")]
    assert len(digest) == 64
    assert "dev_check_001" not in text
    assert not (gdir / "dev_check.json").exists()


def test_sealed_collect_errors_carry_only_the_exception_type(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def boom(name: str) -> Any:
        raise ValueError(f"{SECRET} {name}_007 bad field")

    monkeypatch.setattr(gc, "_collect_async", boom)
    with pytest.raises(gc.SealedCollectError) as caught:
        gc.collect_dataset("dev_v3_check")
    assert str(caught.value) == "dev_v3_check: ValueError (details withheld)"
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    with pytest.raises(ValueError, match=SECRET):
        gc.collect_dataset("dev")
    assert gc.main(["--verify", "--datasets", "dev_v3_check"], collect=gc.collect_dataset) == 1
    out = capsys.readouterr()
    assert "COLLECT FAILED: dev_v3_check: ValueError" in out.err
    assert SECRET not in out.out + out.err and "_007" not in out.out + out.err


@pytest.mark.parametrize(
    "mutate",
    [
        lambda g: g.update(extra=1),
        lambda g: g.update(schema_version="0"),
        lambda g: g.update(dataset="dev_tune"),
        lambda g: g["records"].pop("S_v2"),
    ],
)
def test_allow_diff_still_checks_the_golden_envelope(
    tmp_path: Path, mutate: Callable[[dict[str, Any]], None]
) -> None:
    data = _recorded(tmp_path)
    _change(data, "dev", "dev_001")
    path = tmp_path / "g" / "dev.json"
    golden = json.loads(path.read_text(encoding="utf-8"))
    mutate(golden)
    path.write_bytes(common.dump_bytes(golden))
    assert _verify_allow(tmp_path, data, "dev", {"dev": [_group("dev_001")]}) == 1


@pytest.mark.parametrize("kind", [tuple[str, ...], list[str]])
def test_v3_default_contract_fields_are_dropped_as_tuple_or_list(kind: Any) -> None:
    model = pydantic.create_model("SubTask", bindings=(kind, Field(default_factory=kind)))
    assert common.canon(model()) == {}
    assert common.canon(model(bindings=kind(["x"]))) == {"bindings": ["x"]}


def test_sealed_v3_split_is_registered_hash_only(tmp_path: Path) -> None:
    assert "dev_v3_check" in gc.DATASETS
    assert gc.is_hash_only("dev_v3_check")
    assert gc.golden_path("dev_v3_check", tmp_path).name == "dev_v3_check.sha256.json"
    assert "records" not in gc.build_payload("dev_v3_check", _fresh("dev_v3_check"))


def test_dev_check_mismatch_prints_only_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gdir = tmp_path / "g"
    gdir.mkdir()
    gc.write_dataset("dev_check", _fresh("dev_check"), gdir)
    mutated = _fresh("dev_check")
    mutated["M_v2"]["dev_check_001"]["response"]["claims"][0]["text"] = SECRET + " changed"
    mutated["S_v2"].pop("dev_check_002")
    problems = gc.verify_dataset("dev_check", mutated, gdir)
    print("\n".join(problems))
    out = capsys.readouterr()
    combined = out.out + out.err
    assert "dev_check M_v2: 1/2 mismatched" in combined
    assert "dev_check S_v2: 1/2 missing" in combined
    for forbidden in (SECRET, "claim two", "EV_A", "bi_query", "dev_check_001"):
        assert forbidden not in combined


# --- end-to-end against the committed goldens ------------------------------------------------


def test_verify_against_committed_goldens() -> None:
    golden = _ROOT / "tests" / "golden"
    for name in ("dev.json", "dev_tune.json", "dev_check.sha256.json", "dev_v3_check.sha256.json"):
        raw = (golden / name).read_bytes()
        assert common.find_format_violations(raw) == []
    allow_diff = golden / "allow_diff.json"
    argv = ["--verify", "--allow-diff", str(allow_diff)] if allow_diff.is_file() else ["--verify"]
    assert gc.main(argv) == 0


# --- --allow-diff manifest -------------------------------------------------------------------

_RULE = "EWALLET_MONTHLY_CAP: receipts paid by e-wallet"
_REASON = "v3 dataflow binds the receipt total into the rule step"


def _group(*case_ids: str) -> dict[str, Any]:
    return {"rule": _RULE, "reason": _REASON, "case_ids": list(case_ids)}


def _manifest(tmp: Path, datasets: dict[str, Any]) -> Path:
    path = tmp / "allow.json"
    path.write_text(json.dumps({"datasets": datasets}), encoding="utf-8")
    return path


def _change(data: dict[str, Any], dataset: str, case_id: str) -> None:
    data[dataset]["M_v2"][case_id]["response"]["reason_code"] = f"{SECRET}_changed"


def _verify_allow(
    tmp_path: Path, data: dict[str, Any], dataset: str, datasets: dict[str, Any]
) -> int:
    gdir = str(tmp_path / "g")
    manifest = str(_manifest(tmp_path, datasets))
    args = ["--verify", "--golden-dir", gdir, "--datasets", dataset, "--allow-diff", manifest]
    return gc.main(args, collect=_collect_from(data))


def _recorded(tmp_path: Path) -> dict[str, Any]:
    data = {n: _fresh(n) for n in gc.DATASETS}
    assert (
        gc.main(["--write", "--golden-dir", str(tmp_path / "g")], collect=_collect_from(data)) == 0
    )
    return data


def test_allow_diff_accepts_exactly_declared_changes(tmp_path: Path) -> None:
    data = _recorded(tmp_path)
    _change(data, "dev", "dev_001")
    assert _verify_allow(tmp_path, data, "dev", {"dev": [_group("dev_001")]}) == 0
    assert (
        gc.main(
            ["--verify", "--golden-dir", str(tmp_path / "g"), "--datasets", "dev"],
            collect=_collect_from(data),
        )
        == 1
    )


def test_allow_diff_fails_on_undeclared_change(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = _recorded(tmp_path)
    _change(data, "dev", "dev_001")
    _change(data, "dev", "dev_002")
    assert _verify_allow(tmp_path, data, "dev", {"dev": [_group("dev_001")]}) == 1
    out = capsys.readouterr().out
    assert "dev M_v2 dev_002: differs at" in out
    assert "dev M_v2 dev_001" not in out


def test_allow_diff_fails_on_declared_but_unchanged_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = _recorded(tmp_path)
    _change(data, "dev", "dev_001")
    manifest = {"dev": [_group("dev_001"), _group("dev_002")]}
    assert _verify_allow(tmp_path, data, "dev", manifest) == 1
    assert "dev dev_002: declared in allow-diff but unchanged" in capsys.readouterr().out


def test_allow_diff_without_entry_for_dataset_stays_strict(tmp_path: Path) -> None:
    data = _recorded(tmp_path)
    _change(data, "dev_tune", "dev_tune_001")
    assert _verify_allow(tmp_path, data, "dev_tune", {"dev": [_group("dev_001")]}) == 1


@pytest.mark.parametrize(
    "datasets",
    [
        {"dev": [{"reason": _REASON, "case_ids": ["dev_001"]}]},
        {"dev": [{"rule": _RULE, "reason": "  ", "case_ids": ["dev_001"]}]},
        {"dev": [_group("*")]},
        {"dev": [_group("dev_0*")]},
        {"dev": [_group("dev_00[12]")]},
        {"dev": [_group("dev_00.+")]},
        {"dev": [_group()]},
        {"dev": [_group("dev_001"), _group("dev_001")]},
        {"dev": [{**_group("dev_001"), "glob": "dev_*"}]},
        {"dev": []},
        {"dev_check": {"rule": _RULE, "reason": _REASON, "case_ids": ["dev_check_001"]}},
        {"dev_check": {"rule": _RULE, "reason": _REASON, "max_changed": -1}},
        {"dev_check": {"rule": _RULE, "reason": _REASON, "max_changed": True}},
        {"dev_check": {"rule": _RULE, "max_changed": 1}},
        {"dev_check": [_group("dev_check_001")]},
        {"deev": [_group("dev_001")]},
    ],
)
def test_allow_diff_rejects_invalid_manifest(
    tmp_path: Path, datasets: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(gc.ManifestError):
        gc.load_allow_manifest(_manifest(tmp_path, datasets))
    data = {n: _fresh(n) for n in ("dev", "dev_check")}
    assert _verify_allow(tmp_path, data, "dev", datasets) == 1
    err = capsys.readouterr().err
    assert "ALLOW-DIFF INVALID" in err
    assert "dev_check_001" not in err


def test_allow_diff_rejects_wrong_top_level_shape(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    for payload in ('{"dev": []}', "[]", '{"datasets": [], "extra": 1}', "not json"):
        path.write_text(payload, encoding="utf-8")
        with pytest.raises(gc.ManifestError):
            gc.load_allow_manifest(path)


def test_allow_diff_requires_verify_mode(tmp_path: Path) -> None:
    manifest = str(_manifest(tmp_path, {"dev": [_group("dev_001")]}))
    with pytest.raises(SystemExit):
        gc.main(["--write", "--allow-diff", manifest], collect=_collect_from({}))


def test_allow_diff_hash_only_counts_without_leaking_ids(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = _recorded(tmp_path)
    _change(data, "dev_check", "dev_check_001")
    _change(data, "dev_check", "dev_check_002")
    capsys.readouterr()

    def allowance(limit: int) -> dict[str, Any]:
        return {"dev_check": {"rule": _RULE, "reason": _REASON, "max_changed": limit}}

    assert _verify_allow(tmp_path, data, "dev_check", allowance(2)) == 0
    assert _verify_allow(tmp_path, data, "dev_check", allowance(1)) == 1
    out = capsys.readouterr()
    combined = out.out + out.err
    assert "dev_check: changed=2, max_changed=1" in combined
    for forbidden in (SECRET, "dev_check_001", "dev_check_002", "M_v2", "#"):
        assert forbidden not in combined
