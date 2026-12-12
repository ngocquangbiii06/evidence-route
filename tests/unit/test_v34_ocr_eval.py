import json
from copy import deepcopy
from hashlib import sha256
from unittest.mock import Mock

import pytest

from evidence_route.receipt.ocr_contracts import OcrPageTranscript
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
    assert ev.main(args) == 1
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
