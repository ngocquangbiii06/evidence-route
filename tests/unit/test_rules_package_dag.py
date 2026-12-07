"""AST & runtime verification of the ``evidence_route.rules`` mid-tier DAG and stub (W2b-2)."""

from __future__ import annotations

import ast
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pytest

from evidence_route import rules as rules_pkg
from evidence_route.orchestrator import rules as legacy_rules
from evidence_route.rules.common import _format_vnd
from evidence_route.rules.receipt_helpers import (
    _infer_essential_service_from_receipt as direct_infer_essential,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RULES_DIR = REPO_ROOT / "src" / "evidence_route" / "rules"
STUB_PATH = REPO_ROOT / "src" / "evidence_route" / "orchestrator" / "rules.py"

ALLOWED_THIRD_PARTY = frozenset({"pydantic"})
ALLOWED_INTERNAL_PREFIXES = (
    "evidence_route.contracts",
    "evidence_route.shared",
    "evidence_route.legal",
    "evidence_route.bi",
    "evidence_route.receipt",
    "evidence_route.llm",
    "evidence_route.rules",
)
FORBIDDEN_DOMAINS = frozenset(
    {"orchestrator", "mcp_servers", "planning", "security", "routing", "policy", "api", "eval"}
)
SIBLING_RULE_MODULES = frozenset({"ewallet", "dpl_penalty", "receipt_ratio", "claims"})
ALLOWED_INTERNAL_EDGES: dict[str, set[str]] = {
    "common": set(),
    "receipt_helpers": {"common"},
    "ewallet": {"common", "receipt_helpers"},
    "dpl_penalty": {"common"},
    "receipt_ratio": {"common", "receipt_helpers"},
    "claims": {"common", "receipt_helpers"},
    "__init__": {"common", "receipt_helpers", "ewallet", "dpl_penalty", "receipt_ratio", "claims"},
}


def _iter_imported_modules(path: Path) -> list[tuple[str, bool]]:
    """Return ``(module_name, is_function_local)`` for every import in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[tuple[str, bool]] = []

    def _visit(node: ast.AST, in_func: bool) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((alias.name, in_func))
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"Relative import disallowed in rules/{path.name}."
            if node.module:
                imports.append((node.module, in_func))
        next_in_func = in_func or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for child in ast.iter_child_nodes(node):
            _visit(child, next_in_func)

    _visit(tree, False)
    return imports


def _internal_rules_edges(path: Path) -> set[str]:
    mod_name = path.stem
    edges: set[str] = set()
    for target, _ in _iter_imported_modules(path):
        if target == "evidence_route.rules":
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and node.module == "evidence_route.rules":
                    for alias in node.names:
                        if alias.name in ALLOWED_INTERNAL_EDGES and alias.name != mod_name:
                            edges.add(alias.name)
        elif target.startswith("evidence_route.rules."):
            sub = target.removeprefix("evidence_route.rules.").split(".")[0]
            if sub != mod_name:
                edges.add(sub)
    return edges


def test_rules_package_obeys_mid_tier_dag_import_boundaries() -> None:
    """Every rules/ file imports only stdlib, pydantic, contracts, shared, or leaf domains."""
    py_files = sorted(RULES_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules under src/evidence_route/rules/"
    stdlib = sys.stdlib_module_names

    for path in py_files:
        assert path.parent == RULES_DIR, f"{path} must stay flat under src/evidence_route/rules/."
        for mod, is_local in _iter_imported_modules(path):
            top = mod.split(".", 1)[0]
            assert top not in FORBIDDEN_DOMAINS, f"rules/{path.name} imports forbidden {mod!r}"
            if top == "evidence_route":
                parts = mod.split(".")
                assert len(parts) >= 2 and parts[1] not in FORBIDDEN_DOMAINS, (
                    f"rules/{path.name} imports forbidden upward/peer package: {mod!r}"
                )
                assert any(
                    mod == prefix or mod.startswith(f"{prefix}.")
                    for prefix in ALLOWED_INTERNAL_PREFIXES
                ), f"rules/{path.name} imports disallowed internal module: {mod!r}"
                assert not is_local, f"rules/{path.name} has lazy internal import: {mod!r}"
            else:
                assert top in stdlib or top in ALLOWED_THIRD_PARTY, (
                    f"rules/{path.name} imports unexpected external module: {mod!r}"
                )


def test_rules_internal_dag_is_acyclic_and_siblings_isolated() -> None:
    """Internal ``evidence_route.rules`` graph is layered with zero cycles or sibling edges."""
    py_files = sorted(RULES_DIR.glob("*.py"))
    assert {p.stem for p in py_files} == set(ALLOWED_INTERNAL_EDGES)

    graph: dict[str, set[str]] = {}
    for path in py_files:
        mod = path.stem
        edges = _internal_rules_edges(path)
        disallowed = edges - ALLOWED_INTERNAL_EDGES[mod]
        assert not disallowed, f"rules/{path.name} has disallowed internal edges: {disallowed}"
        graph[mod] = edges

    for sibling in SIBLING_RULE_MODULES:
        cross = graph[sibling] & (SIBLING_RULE_MODULES - {sibling})
        assert not cross, f"rules/{sibling}.py must not import sibling rule modules: {cross}"

    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        assert node not in visiting, f"Cycle detected in evidence_route.rules at {node!r}"
        if node in visited:
            return
        visiting.add(node)
        for nxt in graph.get(node, ()):
            _dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for node in graph:
        _dfs(node)


def test_rules_size_budgets_and_stub_identity() -> None:
    """Rules files stay <= 500L, stub <= 25L, total <= 2030L, with identical stub exports."""
    py_files = sorted(RULES_DIR.glob("*.py"))
    total_lines = 0
    for path in py_files:
        count = len(path.read_text(encoding="utf-8").splitlines())
        assert count <= 500, f"rules/{path.name} exceeded 500-line cap ({count})"
        total_lines += count

    stub_lines = len(STUB_PATH.read_text(encoding="utf-8").splitlines())
    assert stub_lines <= 25, f"orchestrator/rules.py stub exceeded 25 lines ({stub_lines})"
    total_lines += stub_lines
    assert total_lines <= 2030, f"rules domain total line budget exceeded ({total_lines} > 2030)"

    expected_public = set(rules_pkg.__all__)
    assert len(expected_public) == 16
    for sym in expected_public:
        assert getattr(legacy_rules, sym) is getattr(rules_pkg, sym), (
            f"orchestrator.rules.{sym} identity mismatch with evidence_route.rules.{sym}"
        )

    assert legacy_rules._infer_essential_service_from_receipt is direct_infer_essential


@pytest.mark.parametrize(
    "bad_value",
    [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
def test_format_vnd_raises_invalid_operation_for_non_finite_decimal(bad_value: Decimal) -> None:
    """Non-finite Decimals raise ``decimal.InvalidOperation`` (not ``ValueError``)."""
    with pytest.raises(InvalidOperation):
        _format_vnd(bad_value)
    assert _format_vnd(Decimal("1250000.50")) == "1.250.000,5 VND"
    assert _format_vnd(Decimal("-5000")) == "-5.000 VND"
