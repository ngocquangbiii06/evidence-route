import json
from copy import deepcopy
from hashlib import sha256
from unittest.mock import Mock

import pytest

from evidence_route.contracts import EvidenceItem, ToolResult
from evidence_route.receipt.ocr_contracts import OcrPageTranscript, ReceiptFieldRegion
from scripts import v34_ocr_eval as ev
from scripts.render_v34_receipt_benchmark import _receipt_payload


@pytest.fixture(scope="module")
def benchmark():
    report = ev.run_v34_benchmark_eval(mode="precomputed")
    ev.verify_eval_completeness(report)
    assert report["precomputed_lookup_ms"]["p95"] > 0
    for key in ("cold_ort_session_init_ms", "warm_onnx_p50_ms", "warm_onnx_p95_ms"):
        assert report[key] is None
    return report


@pytest.mark.parametrize(
    "key",
    [
        "processed_unique_ids",
        "backend_error_count",
        "raw_ocr_leak_count",
        "unexpected_region_fields",
        "field_exact_match_rate",
    ],
)
def test_gate(benchmark, key, monkeypatch):
    report = deepcopy(benchmark)
    run = report["precomputed"]
    if key == "processed_unique_ids":
        for cohort in ev._SIZES:
            run[cohort][key] = int(cohort == "clean_printed")
    elif key == "field_exact_match_rate":
        run["clean_degraded"][key] = 0.94
    else:
        run["clean_printed"][key] = ["total"] if key == "unexpected_region_fields" else 1
    with pytest.raises(ev.EvalCompletenessError):
        ev.verify_eval_completeness(report, check_thresholds=True)
    monkeypatch.setattr(ev, "run_v34_benchmark_eval", Mock(return_value=report))
    assert ev.main(["--require-complete", "--skip-dataset"]) == 1


@pytest.mark.parametrize(("name", "split"), [("ChEcK.jsonl", "dev"), ("dev.jsonl", "dev_v3_check")])
def test_replay_guard(tmp_path, monkeypatch, benchmark, name, split):
    path = tmp_path / name
    rows = []
    for i, rid in enumerate(("r0801", "r0802"), 1):
        (tmp_path / f"{rid}.json").write_text(json.dumps({"receipt": _receipt_payload(i)}))
        rows.append(json.dumps(dict(case_id=f"hidden{i}", split=split, attached_receipt_ids=[rid])))
    path.write_text("\n".join(rows))
    page = OcrPageTranscript.model_validate_json(
        ev.fixtures.DEFAULT_JSONL.read_bytes().splitlines()[0]
    )
    stub = Mock()
    stub.recognize_image.side_effect = lambda raw: page.model_copy(
        update={"image_sha256": sha256(raw).hexdigest()}
    )
    monkeypatch.setattr(ev, "run_v34_benchmark_eval", Mock(return_value=benchmark))
    monkeypatch.setattr(ev.PrecomputedOcrEngine, "from_files", Mock(return_value=stub))
    out, md = tmp_path / "out.json", tmp_path / "out.md"
    args = ["--dataset", str(path), "--receipts-dir", str(tmp_path)]
    args.extend(["--output-json", str(out), "--output-md", str(md)])
    assert ev.main(args) == 2
    assert not out.exists()
    assert ev.main([*args, "--aggregate-only"]) == 0
    result = ev.run_dev_rendered_replay_eval(
        path, receipts_dir=tmp_path, engine=stub, aggregate_only=True
    )
    ev.verify_eval_completeness(result)
    assert all(group["processed_unique_ids"] == 2 for group in result.values())
    for data in (json.dumps(result), out.read_text(), md.read_text()):
        assert all(token not in data for token in ("hidden", "r0801", "r0802"))
    result["receipts"]["processed_unique_ids"] = 1
    with pytest.raises(ev.EvalCompletenessError):
        ev.verify_eval_completeness(result)


def test_redacted(monkeypatch, capsys):
    failure = Mock(side_effect=OSError("secret /srv/canary-999"))
    monkeypatch.setattr(ev, "run_v34_benchmark_eval", failure)
    assert ev.main([]) == 1
    assert capsys.readouterr() == ("", "op=v34_ocr_eval code=io_error\n")


def test_check_ancestor_is_unrelated(tmp_path):
    path = tmp_path / "checkout_worktree" / "dev.jsonl"
    path.parent.mkdir()
    path.write_text('{"split":"dev"}')
    assert "details" in ev.run_dev_rendered_replay_eval(path, engine=Mock())


def test_locked_directories(tmp_path, monkeypatch):
    repo = tmp_path / "checkout"
    repo.mkdir()
    monkeypatch.setattr(ev.fixtures, "REPO_ROOT", repo)
    assert not ev._is_locked_dataset_path(repo / "dev.jsonl")
    assert ev._is_locked_dataset_path(repo / "Private" / "dev.jsonl")
    monkeypatch.chdir(tmp_path)
    assert ev._is_locked_dataset_path((tmp_path / "test_V3" / "open.jsonl").relative_to(tmp_path))


def test_locked_symlink(tmp_path):
    target = tmp_path / "dev_check.jsonl"
    target.write_text('{"split":"dev"}')
    link = tmp_path / "open.jsonl"
    try:
        link.symlink_to(target)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("Windows symlink privilege required")
    with pytest.raises(ev.AggregateOnlyError):
        ev.run_dev_rendered_replay_eval(link, engine=Mock())


@pytest.mark.parametrize("split", ["dev_check", "PRIVATE", "test_v3", "dev"])
def test_locked_dataset_before_benchmark(tmp_path, monkeypatch, capsys, split):
    path = tmp_path / ("private.jsonl" if split == "dev" else "open.jsonl")
    path.write_text('{"split":"dev"}\n' + json.dumps({"split": split}))
    with pytest.raises(ev.AggregateOnlyError):
        ev.run_dev_rendered_replay_eval(path, engine=Mock())
    init, run = Mock(), Mock()
    monkeypatch.setattr(ev.OnnxPpOcrEngine, "from_local_dir", init)
    monkeypatch.setattr(ev, "run_v34_benchmark_eval", run)
    assert ev.main(["--mode", "onnx", "--dataset", str(path)]) == 2
    assert capsys.readouterr() == ("", "op=v34_ocr_eval code=aggregate_only_required\n")
    init.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize("mode", ["onnx", "both"])
def test_shared_engine(tmp_path, monkeypatch, capsys, mode):
    path = tmp_path / "open.jsonl"
    path.write_text('{"split":"dev"}')
    engine = ev.PrecomputedOcrEngine.from_files(ev.fixtures.DEFAULT_JSONL, ev.fixtures.DEFAULT_META)
    init = Mock(return_value=engine)
    monkeypatch.setattr(ev.OnnxPpOcrEngine, "from_local_dir", init)
    coverage = ev._coverage({"id"}, {"id"})
    receipts = dict(
        coverage, backend_error_count=0, raw_ocr_leak_count=0, unexpected_region_count=0
    )
    replay = Mock(return_value=dict(cases=coverage, receipts=receipts))
    monkeypatch.setattr(ev, "run_dev_rendered_replay_eval", replay)
    assert ev.main(["--mode", mode, "--dataset", str(path)]) == 0
    init.assert_called_once_with(None)
    assert replay.call_args.kwargs["engine"] is engine
    assert json.loads(capsys.readouterr().out)["cold_ort_session_init_ms"] >= 0


@pytest.mark.parametrize("issue", ["null", "malformed", "mismatch", "container", "valid"])
def test_region_authorization(tmp_path, monkeypatch, issue):
    path = tmp_path / "open.jsonl"
    path.write_text('{"case_id":"one","attached_receipt_ids":["r0001"]}')
    (tmp_path / "r0001.json").write_text(json.dumps({"receipt": _receipt_payload(1)}))
    key = "EV_REC_r0001_total"
    evidence = EvidenceItem(
        evidence_id=key,
        run_id="dev",
        agent="receipt",
        tool="receipt_get",
        source_ref="receipt:r0001",
        source_version="v1",
        value=None if issue == "null" else "100",
    )
    field = "subtotal" if issue == "mismatch" else "total"
    region = ReceiptFieldRegion(
        receipt_id="r0001",
        field_name=field,
        evidence_id=f"EV_REC_r0001_{field}",
        bbox=(1, 1, 20, 20),
        polygon=((1, 1), (20, 1), (20, 20), (1, 20)),
        image_width=100,
        image_height=100,
        confidence=0.99,
        image_sha256="a" * 64,
        ocr_fingerprint_id="b" * 64,
    ).model_dump(mode="json")
    regions = (
        [] if issue == "container" else {key: {"bogus": True} if issue == "malformed" else region}
    )
    result = ToolResult(status="ok", evidence=[evidence], data={"field_regions": regions})
    monkeypatch.setattr(ev.LocalOcrReceiptBackend, "get_receipt", Mock(return_value=result))
    report = ev.run_dev_rendered_replay_eval(path, receipts_dir=tmp_path, engine=Mock())
    assert report["receipts"]["unexpected_region_count"] == int(issue != "valid")
    if issue == "valid":
        ev.verify_eval_completeness(report)
    else:
        with pytest.raises(ev.EvalCompletenessError):
            ev.verify_eval_completeness(report)
