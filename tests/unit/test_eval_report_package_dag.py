"""AST, DAG, PEP 420, CLI, and size-budget tests for the ``eval.report`` package."""

from __future__ import annotations

import ast
import graphlib
import subprocess
import sys
from pathlib import Path

from eval import report as report_pkg
from tools import quality_gates

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO_ROOT / "eval" / "report"

ALLOWED_INTERNAL_EDGES: dict[str, set[str]] = {
    "models": set(),
    "verdicts": {"models"},
    "render_sections": {"models", "verdicts"},
    "render": {"models", "verdicts", "render_sections"},
    "adjudication_export": {"models"},
    "adjudication_recompute": {"models"},
    "adjudication_apply": {"models", "verdicts", "adjudication_recompute"},
    "cli": {"models", "render", "adjudication_export", "adjudication_apply"},
    "__init__": {"models", "render", "adjudication_export", "adjudication_apply", "cli"},
    "__main__": {"cli"},
}

ALLOWED_EVAL_EXTERNALS = frozenset({"eval.datasets.schema", "eval.metrics", "eval.stats"})
FORBIDDEN_EVAL_PREFIXES = (
    "eval.grade",
    "eval.runner",
    "eval.taxonomy",
    "eval.v1_bridge",
    "eval._report_parts",
)
EXPECTED_PUBLIC_EXPORTS = (
    "PRIMARY_ALPHA",
    "BlindAdjudicationKey",
    "BlindAdjudicationRow",
    "HumanAdjudication",
    "apply_human_adjudications",
    "export_blind_adjudication_sheet",
    "main",
    "render_json_report",
    "render_markdown_report",
    "write_blind_adjudication_artifacts",
)


def _collect_imports(source_path: Path) -> list[str]:
    parsed = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    found: list[str] = []
    for stmt in ast.walk(parsed):
        if isinstance(stmt, ast.Import):
            found.extend(item.name for item in stmt.names)
        elif isinstance(stmt, ast.ImportFrom):
            assert stmt.level == 0, f"Relative import forbidden in {source_path.name}"
            if stmt.module:
                found.append(stmt.module)
    return found


def test_eval_report_internal_dag_acyclic_and_decoupled() -> None:
    """``eval.report`` obeys the layered acyclic DAG with render decoupled from adjudication."""
    module_files = sorted(REPORT_DIR.glob("*.py"))
    assert {p.stem for p in module_files} == set(ALLOWED_INTERNAL_EDGES)

    adjacency: dict[str, set[str]] = {}
    for file_path in module_files:
        mod = file_path.stem
        internal: set[str] = set()
        for mod_target in _collect_imports(file_path):
            assert not any(
                mod_target == bad or mod_target.startswith(f"{bad}.")
                for bad in FORBIDDEN_EVAL_PREFIXES
            ), f"eval/report/{file_path.name} imports forbidden module {mod_target!r}"
            if mod_target == "eval.report":
                raise AssertionError(f"eval/report/{file_path.name} must not import eval.report")
            if mod_target.startswith("eval.report."):
                dep = mod_target.removeprefix("eval.report.").split(".")[0]
                if dep != mod:
                    internal.add(dep)
            elif mod_target.startswith("eval."):
                assert mod_target in ALLOWED_EVAL_EXTERNALS, (
                    f"eval/report/{file_path.name} imports disallowed eval module {mod_target!r}"
                )
        unexpected = internal - ALLOWED_INTERNAL_EDGES[mod]
        assert not unexpected, f"eval/report/{file_path.name} has disallowed edges: {unexpected}"
        adjacency[mod] = internal

    topo_order = list(graphlib.TopologicalSorter(adjacency).static_order())
    assert set(topo_order) == set(ALLOWED_INTERNAL_EDGES)
    assert "adjudication_apply" not in adjacency["render"]
    assert "render" not in adjacency["adjudication_apply"]


def test_eval_report_pep420_line_budgets_and_zero_gate_debt() -> None:
    """PEP 420 layout, <=500L/file, <=2160L total, shared stdio, and 0 gate findings hold."""
    assert not (REPO_ROOT / "eval" / "__init__.py").exists()
    assert not (REPO_ROOT / "eval" / "report.py").exists()
    assert not (REPO_ROOT / "eval" / "_report_parts").exists()

    report_files = sorted(REPORT_DIR.glob("*.py"))
    counts = {p.name: len(p.read_text(encoding="utf-8").splitlines()) for p in report_files}
    for name, count in counts.items():
        assert count <= 500, f"eval/report/{name} exceeds 500 lines ({count}L)"
    total = sum(counts.values())
    assert total <= 2160, f"eval/report/** total is {total}L (> 2160L)"

    cli_imports = _collect_imports(REPORT_DIR / "cli.py")
    assert "evidence_route.shared.stdio" in cli_imports
    assert "_configure_utf8_stdio" not in (REPORT_DIR / "cli.py").read_text(encoding="utf-8")

    cfg = quality_gates.load_config(REPO_ROOT)
    gate_report, _ = quality_gates.collect(REPO_ROOT, cfg)
    owned_rel = {p.relative_to(REPO_ROOT).as_posix() for p in report_files}
    owned_violations = [key for key, paths in gate_report.paths.items() if paths & owned_rel]
    assert not owned_violations, f"Quality-gate debt in eval/report/**: {owned_violations}"
    assert "dup:5f2d4107045b0bcd" not in gate_report.paths
    owned_strict = [msg for path, msg in gate_report.strict if path in owned_rel]
    assert not owned_strict, f"Strict ruff findings in eval/report/**: {owned_strict}"


def test_eval_report_reexports_and_cli_module_help() -> None:
    """Public ``eval.report`` exports stay intact and ``python -m eval.report --help`` exits 0."""
    for sym in EXPECTED_PUBLIC_EXPORTS:
        assert hasattr(report_pkg, sym), f"Missing public export {sym!r} on eval.report"

    completed = subprocess.run(
        [sys.executable, "-m", "eval.report", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--report-json" in completed.stdout
    assert "--adjudications" in completed.stdout
    assert "--export-adjudication-sheet" in completed.stdout
