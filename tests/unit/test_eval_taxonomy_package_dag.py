"""AST, DAG, PEP 420, CLI, and budget verification for ``eval.taxonomy`` & schema."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import get_args

from eval import taxonomy as taxonomy_pkg
from eval.datasets.schema import (
    DIFFICULTY_TAG_ORDER,
    SCENARIO_FAMILY_ORDER,
    DifficultyTag,
    ScenarioFamily,
)
from eval.taxonomy import cli as taxonomy_cli
from tools import quality_gates

REPO_ROOT = Path(__file__).resolve().parents[2]
TAXONOMY_DIR = REPO_ROOT / "eval" / "taxonomy"
SCHEMA_PATH = REPO_ROOT / "eval" / "datasets" / "schema.py"

ALLOWED_INTERNAL_EDGES: dict[str, set[str]] = {
    "models": set(),
    "legal": {"models"},
    "matchers": {"models", "legal"},
    "classify": {"models", "legal", "matchers"},
    "receipt_acc": {"models"},
    "summary": {"models", "legal", "classify", "receipt_acc"},
    "render": {"models"},
    "loader": {"models"},
    "cli": {"models", "loader", "summary", "render"},
    "__init__": {
        "models",
        "legal",
        "classify",
        "receipt_acc",
        "summary",
        "render",
        "loader",
        "cli",
    },
    "__main__": {"cli"},
}

ALLOWED_EVAL_EXTERNALS = frozenset({"eval.common.bi_time", "eval.datasets.schema", "eval.grade"})
FORBIDDEN_EVAL_PREFIXES = (
    "eval.report",
    "eval.metrics",
    "eval.runner",
    "eval.v1_bridge",
    "eval._taxonomy_parts",
)
REQUIRED_EXPORTS = frozenset(
    """
    ALLOWED_TAXONOMY_SPLITS CaseErrorDiagnosis DEFAULT_RECEIPTS_DIR ERROR_LAYER_ORDER
    FAILURE_LAYER_ORDER LayerStat ReceiptFieldAccuracy SEALED_SPLITS SliceTaxonomySummary
    TaxonomyCaseRecord TaxonomySummary assert_allowed_taxonomy_case assert_allowed_taxonomy_path
    build_taxonomy_summary classify_case_error compute_legal_recall_at_k
    compute_receipt_field_accuracy is_sealed_taxonomy_path load_taxonomy_records
    main normalize_article_ref render_taxonomy_json render_taxonomy_markdown
    """.split()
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


def _internal_taxonomy_edges(path: Path) -> set[str]:
    mod_name = path.stem
    edges: set[str] = set()
    for target in _iter_imported_modules(path):
        if target.startswith("eval.taxonomy."):
            sub = target.removeprefix("eval.taxonomy.").split(".")[0]
            if sub != mod_name:
                edges.add(sub)
        elif target == "eval.taxonomy":
            raise AssertionError(f"{path.name} must not import top-level eval.taxonomy.")
    return edges


def test_eval_taxonomy_internal_dag_is_acyclic_and_bounded() -> None:
    """Internal ``eval.taxonomy`` graph obeys the layered DAG with zero cycles."""
    py_files = sorted(TAXONOMY_DIR.glob("*.py"))
    assert {p.stem for p in py_files} == set(ALLOWED_INTERNAL_EDGES)

    graph: dict[str, set[str]] = {}
    for path in py_files:
        mod = path.stem
        for target in _iter_imported_modules(path):
            assert not any(
                target == pfx or target.startswith(f"{pfx}.") for pfx in FORBIDDEN_EVAL_PREFIXES
            ), f"eval/taxonomy/{path.name} imports forbidden module {target!r}"
            if target.startswith("eval.") and not target.startswith("eval.taxonomy."):
                assert target in ALLOWED_EVAL_EXTERNALS, (
                    f"eval/taxonomy/{path.name} imports disallowed eval module {target!r}"
                )
        edges = _internal_taxonomy_edges(path)
        disallowed = edges - ALLOWED_INTERNAL_EDGES[mod]
        assert not disallowed, f"eval/taxonomy/{path.name} has disallowed edges: {disallowed}"
        graph[mod] = edges

    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        assert node not in visiting, f"Cycle detected in eval.taxonomy at {node!r}"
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
    """PEP 420 invariant, line budgets (<=500L/file, <=3020L combined), and 0 debt hold."""
    assert not (REPO_ROOT / "eval" / "__init__.py").exists()
    assert not (REPO_ROOT / "eval" / "taxonomy.py").exists()
    assert not (REPO_ROOT / "eval" / "_taxonomy_parts").exists()

    tax_files = sorted(TAXONOMY_DIR.glob("*.py"))
    tax_lines = 0
    for path in tax_files:
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 500, f"{path.name} exceeds 500 lines ({len(lines)}L)"
        tax_lines += len(lines)

    schema_lines = len(SCHEMA_PATH.read_text(encoding="utf-8").splitlines())
    assert schema_lines <= 537, f"eval/datasets/schema.py grew to {schema_lines}L (> 537L)"
    combined = tax_lines + schema_lines
    assert combined <= 3020, f"Combined eval/taxonomy + schema is {combined}L (> 3020L)"

    cfg = quality_gates.load_config(REPO_ROOT)
    report, _ = quality_gates.collect(REPO_ROOT, cfg)
    owned = {p.relative_to(REPO_ROOT).as_posix() for p in tax_files}
    offending = [k for k, paths in report.paths.items() if paths & owned]
    assert not offending, f"Quality-gate violations in eval/taxonomy: {offending}"
    strict_owned = [msg for path, msg in report.strict if path in owned]
    assert not strict_owned, f"Strict ruff findings in eval/taxonomy: {strict_owned}"
    assert "dup:0f5e479af1e5f129" not in report.violations


def _run_module(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_public_exports_schema_orders_and_cli_entrypoints() -> None:
    """All 23 public exports, deduplicated schema orders, and CLI entrypoints work."""
    assert set(taxonomy_pkg.__all__) == REQUIRED_EXPORTS
    for name in REQUIRED_EXPORTS:
        assert hasattr(taxonomy_pkg, name), f"Missing export {name!r} on eval.taxonomy"

    assert SCENARIO_FAMILY_ORDER == get_args(ScenarioFamily)
    assert DIFFICULTY_TAG_ORDER == get_args(DifficultyTag)
    assert taxonomy_cli._repo_root() == REPO_ROOT

    tax_help = _run_module("eval.taxonomy", "--help")
    assert tax_help.returncode == 0, tax_help.stderr
    assert "python -m eval.taxonomy" in tax_help.stdout

    schema_check = _run_module("eval.datasets.schema", "eval/datasets/dev.jsonl")
    assert schema_check.returncode == 0, schema_check.stderr
    assert "Dataset OK (dev.jsonl)" in schema_check.stdout
