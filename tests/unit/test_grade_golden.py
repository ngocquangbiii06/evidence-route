"""Unit tests for the G4 grading/taxonomy/metrics/report golden harness."""

from __future__ import annotations

import copy
import importlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> Any:
    scripts = str(_ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return importlib.import_module(name)


common = _load("_golden_common")
gg = _load("grade_golden")

ALL_FILES = [name for ds in gg.DATASETS for name in gg.output_names(ds)]
JSON_FILES = [name for name in ALL_FILES if name.endswith(".json")]
MD_FILES = [name for name in ALL_FILES if name.endswith(".md")]
VARIANT = "S_v2"
Outputs = dict[str, bytes]


@pytest.fixture(scope="module")
def fresh() -> dict[str, Outputs]:
    return {ds: gg.build_outputs(ds, gg.GOLDEN_DIR) for ds in gg.DATASETS}


@pytest.fixture
def golden(tmp_path: Path) -> Path:
    for name in ALL_FILES:
        (tmp_path / name).write_bytes((gg.GOLDEN_DIR / name).read_bytes())
    return tmp_path


def _verify(
    golden_dir: Path, fresh: dict[str, Outputs], capsys: pytest.CaptureFixture[str]
) -> tuple[int, str]:
    code = gg.main(
        ["--verify", "--golden-dir", str(golden_dir)], build=lambda name, _dir: fresh[name]
    )
    return code, capsys.readouterr().out


def _mutate_json(path: Path, mutate: Callable[[dict[str, Any]], None]) -> None:
    data = json.loads(path.read_bytes())
    mutate(data)
    path.write_bytes(common.dump_bytes(data))


def _first_case(data: dict[str, Any]) -> str:
    return next(iter(data["variants"][VARIANT]["grades"]))


def _flip_task_success(data: dict[str, Any]) -> None:
    grade = data["variants"][VARIANT]["grades"][_first_case(data)]
    grade["task_success"] = not grade["task_success"]


def _flip_check_boolean(data: dict[str, Any]) -> None:
    grade = data["variants"]["M_v2"]["grades"][_first_case(data)]
    grade["no_prompt_leak"] = not grade["no_prompt_leak"]


def _change_error_layer(data: dict[str, Any]) -> None:
    diagnoses = data["variants"][VARIANT]["taxonomy"]["diagnoses"]
    diagnoses[0]["layer"] = "grader" if diagnoses[0]["layer"] != "grader" else "none"


def _change_recall(data: dict[str, Any]) -> None:
    recalls = data["variants"]["M_v2"]["legal_recall_at_k"]
    case_id = next(cid for cid, value in recalls.items() if value is not None)
    recalls[case_id] = 0.0 if recalls[case_id] else 1.0


def _change_recall_count(data: dict[str, Any]) -> None:
    data["variants"]["M_v2"]["taxonomy"]["legal_recall_cases"] += 1


def _change_numerator(data: dict[str, Any]) -> None:
    data["metrics"]["systems"]["M_v2"]["claims_grounded"] -= 1


def _change_denominator(data: dict[str, Any]) -> None:
    data["metrics"]["systems"]["M_v2"]["claims_total"] += 1


def _change_system_ci(data: dict[str, Any]) -> None:
    data["metrics"]["systems"][VARIANT]["ci_95_low_pct"] += 0.5


def _change_paired_ci(data: dict[str, Any]) -> None:
    data["metrics"]["primary_m_vs_s"]["ci_95_high_pct"] += 0.5


def _change_mcnemar_p(data: dict[str, Any]) -> None:
    data["metrics"]["primary_m_vs_s"]["mcnemar"]["p_value"] *= 2


def _change_adjudicated_metric(data: dict[str, Any]) -> None:
    data["adjudication"]["adjudicated_metrics"]["systems"]["K_v2"]["task_success_count"] += 1


def _change_adjudication_row(data: dict[str, Any]) -> None:
    data["adjudication"]["rows"][0]["digest"] = "0" * 64


MUTATIONS: list[tuple[str, str, Callable[[dict[str, Any]], None], str]] = [
    ("task_success", "g4_dev", _flip_task_success, "$.variants.S_v2.grades."),
    ("check_boolean", "g4_dev", _flip_check_boolean, "$.variants.M_v2.grades."),
    ("error_layer", "g4_dev", _change_error_layer, "$.variants.S_v2.taxonomy.diagnoses[0].layer"),
    ("recall_value", "g4_dev_tune", _change_recall, "$.variants.M_v2.legal_recall_at_k."),
    ("recall_count", "g4_dev_tune", _change_recall_count, "legal_recall_cases"),
    ("numerator", "g4_dev", _change_numerator, "$.metrics.systems.M_v2.claims_grounded"),
    ("denominator", "g4_dev", _change_denominator, "$.metrics.systems.M_v2.claims_total"),
    ("system_ci", "g4_dev", _change_system_ci, "$.metrics.systems.S_v2.ci_95_low_pct"),
    ("paired_ci", "g4_dev", _change_paired_ci, "$.metrics.primary_m_vs_s.ci_95_high_pct"),
    ("mcnemar", "g4_dev", _change_mcnemar_p, "$.metrics.primary_m_vs_s.mcnemar.p_value"),
    ("adjudicated", "g4_dev", _change_adjudicated_metric, "$.adjudication.adjudicated_metrics"),
    ("adjudication_row", "g4_dev", _change_adjudication_row, "$.adjudication.rows[0].digest"),
]


def test_golden_files_exist_and_cover_both_datasets() -> None:
    assert ALL_FILES == [
        "g4_dev.json",
        "g4_dev.md",
        "g4_dev_adjudicated.md",
        "g4_dev_tune.json",
        "g4_dev_tune.md",
    ]
    assert all((gg.GOLDEN_DIR / name).is_file() for name in ALL_FILES)


def test_verify_committed_goldens_in_process(
    fresh: dict[str, Outputs], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _verify(gg.GOLDEN_DIR, fresh, capsys)
    assert code == 0, out
    assert "golden OK: dev\n" in out
    assert "golden OK: dev_tune\n" in out


@pytest.mark.parametrize("hashseed", ["1", "42"])
def test_verify_end_to_end_subprocess_is_hashseed_invariant(hashseed: str) -> None:
    env = {**os.environ, "PYTHONHASHSEED": hashseed}
    proc = subprocess.run(
        [sys.executable, str(_ROOT / "scripts" / "grade_golden.py"), "--verify"],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.splitlines() == ["golden OK: dev", "golden OK: dev_tune"]


@pytest.mark.parametrize("filename", ALL_FILES)
def test_golden_format_is_utf8_lf_without_bom_or_path_leaks(filename: str) -> None:
    data = (gg.GOLDEN_DIR / filename).read_bytes()
    assert common.find_format_violations(data) == []
    assert not data.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in data
    assert data.endswith(b"\n")
    data.decode("utf-8")


def test_goldens_do_not_leak_eval_case_queries() -> None:
    common.ensure_repo_importable()
    text = "".join((gg.GOLDEN_DIR / name).read_text(encoding="utf-8") for name in ALL_FILES)
    for dataset in gg.DATASETS:
        cases = gg.load_cases(dataset)
        assert cases
        assert not [case.case_id for case in cases if case.query in text]


def test_write_roundtrip_is_byte_identical_to_committed(
    fresh: dict[str, Outputs], tmp_path: Path
) -> None:
    code = gg.main(["--write", "--golden-dir", str(tmp_path)], build=lambda name, _dir: fresh[name])
    assert code == 0
    for name in ALL_FILES:
        assert (tmp_path / name).read_bytes() == (gg.GOLDEN_DIR / name).read_bytes()


def test_adjudication_covers_pass_to_fail_and_fail_to_pass() -> None:
    data = json.loads((gg.GOLDEN_DIR / "g4_dev.json").read_bytes())
    adjudication = data["adjudication"]
    flips = [
        (row["auto_task_success"], adjudication["human_task_success"][row["item_id"]])
        for row in adjudication["rows"]
    ]
    assert (True, False) in flips
    assert (False, True) in flips
    assert adjudication["adjudication_summary"]["overrides_count"] >= 2


def test_adjudicated_report_differs_only_by_adjudication_sections() -> None:
    auto = (gg.GOLDEN_DIR / "g4_dev.md").read_text(encoding="utf-8").splitlines()
    adjudicated = (gg.GOLDEN_DIR / "g4_dev_adjudicated.md").read_text(encoding="utf-8")
    assert set(auto) <= set(adjudicated.splitlines())
    assert "Human Adjudication" in adjudicated


@pytest.mark.parametrize(("label", "stem", "mutate", "expected_path"), MUTATIONS)
def test_json_mutation_is_detected(
    label: str,
    stem: str,
    mutate: Callable[[dict[str, Any]], None],
    expected_path: str,
    golden: Path,
    fresh: dict[str, Outputs],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _mutate_json(golden / f"{stem}.json", mutate)
    code, out = _verify(golden, fresh, capsys)
    assert code == 1, label
    assert f"{stem}.json: differs at " in out
    assert expected_path in out
    assert out.count("golden OK") == 1


@pytest.mark.parametrize("filename", ["g4_dev.md", "g4_dev_adjudicated.md", "g4_dev_tune.md"])
def test_single_markdown_line_mutation_is_detected(
    filename: str,
    golden: Path,
    fresh: dict[str, Outputs],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = golden / filename
    lines = path.read_text(encoding="utf-8").split("\n")
    target = next(i for i, line in enumerate(lines) if line.startswith("| `M_v2`"))
    lines[target] = lines[target].replace("100.00%", "99.00%", 1)
    path.write_bytes("\n".join(lines).encode("utf-8"))
    code, out = _verify(golden, fresh, capsys)
    assert code == 1
    assert f"{filename}: differs at line {target + 1}" in out


def test_missing_golden_and_format_violation_are_reported(
    golden: Path, fresh: dict[str, Outputs], capsys: pytest.CaptureFixture[str]
) -> None:
    (golden / "g4_dev_tune.md").unlink()
    path = golden / "g4_dev.md"
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    code, out = _verify(golden, fresh, capsys)
    assert code == 1
    assert "g4_dev_tune.md: golden file missing" in out
    assert "g4_dev.md: format violation utf8_bom" in out


def test_mutation_output_never_echoes_values(
    golden: Path, fresh: dict[str, Outputs], capsys: pytest.CaptureFixture[str]
) -> None:
    _mutate_json(golden / "g4_dev.json", _change_numerator)
    _, out = _verify(golden, fresh, capsys)
    value = json.loads((gg.GOLDEN_DIR / "g4_dev.json").read_bytes())
    claims = str(value["metrics"]["systems"]["M_v2"]["claims_grounded"])
    assert claims not in out.replace("g4_dev.json", "")


def test_rebuilt_inputs_are_deterministic_and_valid() -> None:
    common.ensure_repo_importable()
    g1 = json.loads((gg.GOLDEN_DIR / "dev.json").read_bytes())["records"]
    cases = gg.load_cases("dev")
    first = gg.build_execution_records(cases, g1)
    second = gg.build_execution_records(cases, copy.deepcopy(g1))
    assert set(first) == set(common.VARIANTS)
    for variant in common.VARIANTS:
        assert [r.grade for r in first[variant]] == [r.grade for r in second[variant]]
        assert all(step.latency_ms == 0 for r in first[variant] for step in r.trace)
        assert len(first[variant]) == len(cases)


def test_error_g1_record_is_rejected() -> None:
    with pytest.raises(ValueError, match="no response"):
        gg.rebuild_run({"run_id": "x", "error": "TimeoutError"})
