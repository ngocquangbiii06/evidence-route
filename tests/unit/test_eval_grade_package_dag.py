"""AST, DAG, PEP 420, CLI, and budget verification for ``eval.grade`` & ``eval.common.bi_time``."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from eval import grade as grade_pkg
from eval.common.bi_time import (
    extract_months_from_normalized,
    full_year_from_iso_bounds,
    month_from_iso_bounds,
    parse_iso_ymd,
)
from tools import quality_gates

REPO_ROOT = Path(__file__).resolve().parents[2]
GRADE_DIR = REPO_ROOT / "eval" / "grade"
BI_TIME_PATH = REPO_ROOT / "eval" / "common" / "bi_time.py"

ALLOWED_INTERNAL_EDGES: dict[str, set[str]] = {
    "models": set(),
    "values": {"models"},
    "legal_refs": {"models"},
    "legal_clauses": {"models", "values", "legal_refs"},
    "bi": {"models", "values"},
    "receipt": {"models", "values"},
    "facts": {"models", "values", "legal_refs", "legal_clauses", "bi", "receipt"},
    "clarification": {"models"},
    "safety": {"models"},
    "case": {"models", "facts", "clarification", "safety"},
    "cli": {"case"},
    "__init__": {"models", "values", "legal_refs", "facts", "case"},
    "__main__": {"cli"},
}

ALLOWED_EVAL_EXTERNALS = frozenset({"eval.common.bi_time", "eval.datasets.schema"})
FORBIDDEN_EVAL_PREFIXES = (
    "eval.report",
    "eval.taxonomy",
    "eval.metrics",
    "eval.runner",
    "eval.v1_bridge",
    "eval._grade_parts",
)
REQUIRED_EXPORTS = (
    "BEHAVIOR_TO_STATUS",
    "KNOWN_RULE_IDS",
    "CaseGrade",
    "FactCheck",
    "grade_case",
    "grade_dataset",
    "_extract_numbers",
    "_match_article_ref",
    "_match_bool",
    "_match_number",
    "_match_required_fact",
)


def _iter_imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"Relative import disallowed in {path.name}."
            if node.module:
                imports.append(node.module)
    return imports


def _internal_grade_edges(path: Path) -> set[str]:
    mod_name = path.stem
    edges: set[str] = set()
    for target in _iter_imported_modules(path):
        if target.startswith("eval.grade."):
            sub = target.removeprefix("eval.grade.").split(".")[0]
            if sub != mod_name:
                edges.add(sub)
        elif target == "eval.grade":
            raise AssertionError(f"{path.name} must not import top-level eval.grade.")
    return edges


def test_eval_grade_internal_dag_is_acyclic_and_bounded() -> None:
    """Internal ``eval.grade`` graph obeys the layered DAG with zero cycles."""
    py_files = sorted(GRADE_DIR.glob("*.py"))
    assert {p.stem for p in py_files} == set(ALLOWED_INTERNAL_EDGES)

    graph: dict[str, set[str]] = {}
    for path in py_files:
        mod = path.stem
        for target in _iter_imported_modules(path):
            assert not any(
                target == pfx or target.startswith(f"{pfx}.") for pfx in FORBIDDEN_EVAL_PREFIXES
            ), f"eval/grade/{path.name} imports forbidden module {target!r}"
            if target.startswith("eval.") and not target.startswith("eval.grade."):
                assert target in ALLOWED_EVAL_EXTERNALS, (
                    f"eval/grade/{path.name} imports disallowed eval module {target!r}"
                )
        edges = _internal_grade_edges(path)
        disallowed = edges - ALLOWED_INTERNAL_EDGES[mod]
        assert not disallowed, f"eval/grade/{path.name} has disallowed internal edges: {disallowed}"
        graph[mod] = edges

    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        assert node not in visiting, f"Cycle detected in eval.grade at {node!r}"
        if node in visited:
            return
        visiting.add(node)
        for nxt in graph.get(node, ()):
            _dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for node in graph:
        _dfs(node)


def test_pep420_layout_size_budgets_and_zero_gate_violations() -> None:
    """PEP 420 invariant, line budgets (<=460L/file, <=2740L total), and 0 gate debt hold."""
    assert not (REPO_ROOT / "eval" / "__init__.py").exists()
    assert not (REPO_ROOT / "eval" / "grade.py").exists()
    assert not (REPO_ROOT / "eval" / "_grade_parts").exists()
    assert BI_TIME_PATH.is_file()

    target_files = [BI_TIME_PATH, *sorted(GRADE_DIR.glob("*.py"))]
    total_lines = 0
    for path in target_files:
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 460, f"{path.name} exceeds 460 lines ({len(lines)}L)"
        total_lines += len(lines)
    assert total_lines <= 2740, f"Combined eval/grade + bi_time is {total_lines}L (> 2740L)"

    cfg = quality_gates.load_config(REPO_ROOT)
    report, _ = quality_gates.collect(REPO_ROOT, cfg)
    owned = {p.relative_to(REPO_ROOT).as_posix() for p in target_files}
    offending = [k for k, paths in report.paths.items() if paths & owned]
    assert not offending, f"Quality-gate violations in eval/grade or bi_time: {offending}"
    strict_owned = [msg for path, msg in report.strict if path in owned]
    assert not strict_owned, f"Strict ruff findings in eval/grade or bi_time: {strict_owned}"


def test_eval_grade_exports_and_cli_module_entrypoint() -> None:
    """All legacy exports live on ``eval.grade`` and ``python -m eval.grade --help`` exits 0."""
    for name in REQUIRED_EXPORTS:
        assert hasattr(grade_pkg, name), f"Missing export {name!r} on eval.grade"

    proc = subprocess.run(
        [sys.executable, "-m", "eval.grade", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--dataset" in proc.stdout and "--results" in proc.stdout


def test_eval_common_bi_time_helpers() -> None:
    """Shared ``eval.common.bi_time`` helpers preserve exact ISO bound and month parsing."""
    assert parse_iso_ymd("2025-12-01") == (2025, 12, 1)
    assert parse_iso_ymd("2025/12/01") is None
    assert month_from_iso_bounds("2025-12-01", "2026-01-01") == (2025, 12)
    assert month_from_iso_bounds("2025-01-01", "2025-03-01") is None
    assert month_from_iso_bounds("2025-01-02", "2025-02-01") is None
    assert full_year_from_iso_bounds("2025-01-01", "2026-01-01") == 2025
    assert full_year_from_iso_bounds("2025-01-01", "2025-04-01") is None
    extracted = extract_months_from_normalized(
        "doanh thu [2025-11-01, 2025-12-01) so với tháng 12 năm 2025 và 01/2026 (2026-02)"
    )
    assert extracted == {(2025, 11), (2025, 12), (2026, 1), (2026, 2)}
