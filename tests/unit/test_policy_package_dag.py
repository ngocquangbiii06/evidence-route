"""AST & runtime verification of the ``evidence_route.policy`` mid-tier DAG and stub."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from evidence_route import policy as policy_pkg
from evidence_route.contracts import GuardVerdict, PolicyDecision, PolicyInput
from evidence_route.orchestrator import policy as legacy_policy
from evidence_route.policy import clarify as policy_clarify
from evidence_route.policy import decide as policy_decide
from scripts._golden_common import BoundarySpies

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = REPO_ROOT / "src" / "evidence_route" / "policy"
POLICY_STUB_PATH = REPO_ROOT / "src" / "evidence_route" / "orchestrator" / "policy.py"

ALLOWED_INTERNAL_PREFIXES = (
    "evidence_route.contracts",
    "evidence_route.shared",
    "evidence_route.legal",
    "evidence_route.bi",
    "evidence_route.receipt",
    "evidence_route.llm",
    "evidence_route.policy",
)
FORBIDDEN_DOMAINS = frozenset(
    "orchestrator mcp_servers rules security routing planning api eval".split()
)
ALLOWED_INTERNAL_EDGES: dict[str, set[str]] = {
    "clarify": set(),
    "decide": {"clarify"},
    "__init__": {"clarify", "decide"},
}


def _iter_imported_modules(path: Path) -> list[str]:
    """Return every imported module path in ``path`` (resolving relative imports)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = "evidence_route.policy"
                if node.module:
                    imports.append(f"{base}.{node.module}")
                else:
                    imports.extend(f"{base}.{alias.name}" for alias in node.names)
            elif node.module:
                imports.append(node.module)
    return imports


def _internal_policy_edges(path: Path) -> set[str]:
    mod_name = path.stem
    edges: set[str] = set()
    for target in _iter_imported_modules(path):
        if target.startswith("evidence_route.policy."):
            sub = target.removeprefix("evidence_route.policy.").split(".")[0]
            if sub != mod_name:
                edges.add(sub)
        elif target == "evidence_route.policy":
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "evidence_route.policy":
                    for alias in node.names:
                        if alias.name in ALLOWED_INTERNAL_EDGES and alias.name != mod_name:
                            edges.add(alias.name)
    return edges


def test_policy_package_obeys_mid_tier_dag_imports() -> None:
    """Every ``policy/`` module imports only stdlib, contracts, shared, leaf, and policy.*."""
    py_files = sorted(POLICY_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules under src/evidence_route/policy/"
    stdlib = sys.stdlib_module_names

    for path in py_files:
        for mod in _iter_imported_modules(path):
            top = mod.split(".", 1)[0]
            if top == "evidence_route":
                parts = mod.split(".")
                assert len(parts) >= 2
                assert parts[1] not in FORBIDDEN_DOMAINS, (
                    f"{path.name} imports forbidden internal domain: {mod!r}"
                )
                assert any(
                    mod == prefix or mod.startswith(f"{prefix}.")
                    for prefix in ALLOWED_INTERNAL_PREFIXES
                ), f"{path.name} has forbidden internal import: {mod!r}"
            else:
                assert top in stdlib, f"{path.name} imports non-stdlib module: {mod!r}"
                assert top not in FORBIDDEN_DOMAINS


def test_policy_internal_dag_is_acyclic_and_layered() -> None:
    """Internal ``evidence_route.policy`` imports match the layered DAG with zero cycles."""
    py_files = sorted(POLICY_DIR.glob("*.py"))
    actual_modules = {p.stem for p in py_files}
    assert actual_modules == set(ALLOWED_INTERNAL_EDGES), (
        f"Unexpected policy modules: {sorted(actual_modules)}"
    )

    graph: dict[str, set[str]] = {}
    for path in py_files:
        edges = _internal_policy_edges(path)
        allowed = ALLOWED_INTERNAL_EDGES[path.stem]
        assert edges <= allowed, (
            f"{path.name} imports unexpected policy submodules: {sorted(edges - allowed)}"
        )
        graph[path.stem] = edges

    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        assert node not in visiting, f"Cycle detected in policy DAG at {node!r}"
        if node in visited:
            return
        visiting.add(node)
        for nxt in graph[node]:
            _dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for module in graph:
        _dfs(module)


def test_policy_modules_and_stub_within_line_budgets() -> None:
    """Policy stub stays <= 25 lines and policy/** + stub stays <= 590 lines."""
    stub_lines = len(POLICY_STUB_PATH.read_text(encoding="utf-8").splitlines())
    assert stub_lines <= 25, f"orchestrator/policy.py stub is {stub_lines} lines (> 25)"

    total_lines = stub_lines
    for path in sorted(POLICY_DIR.rglob("*.py")):
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= 500, f"{path.name} is {line_count} lines (> 500)"
        total_lines += line_count
    assert total_lines <= 590, f"policy/** + policy stub is {total_lines} lines (> 590)"


def test_policy_stub_preserves_symbol_identity_and_boundary_spies() -> None:
    """``decide_policy`` and clarification symbols keep exact object identity for BoundarySpies."""
    assert legacy_policy.decide_policy is policy_pkg.decide_policy
    assert policy_pkg.decide_policy is policy_decide.decide_policy

    for name in ("DEFAULT_CLARIFICATION_FALLBACK", "build_clarification_question"):
        assert getattr(legacy_policy, name) is getattr(policy_pkg, name)
        assert getattr(policy_pkg, name) is getattr(policy_clarify, name)

    sample_input = PolicyInput(
        planned_agents=frozenset({"legal"}),
        executed_tool_statuses={"legal": ("ok",)},
        has_verified_claims=True,
    )
    with BoundarySpies() as spies:
        assert legacy_policy.decide_policy(sample_input) == PolicyDecision(
            action="answer", reason_code="verified"
        )
        assert policy_pkg.decide_policy(sample_input) == PolicyDecision(
            action="answer", reason_code="verified"
        )
        assert len(spies.policy) == 2
        assert all(entry["point"] == "decide_policy" for entry in spies.policy)


def test_policy_public_entrypoints_smoke() -> None:
    """Direct ``evidence_route.policy`` calls preserve decision and clarification semantics."""
    blocked = policy_pkg.decide_policy(
        PolicyInput(
            guard_verdict=GuardVerdict(decision="block", reason_code="guard_direct_override"),
            has_verified_claims=True,
        )
    )
    assert blocked == PolicyDecision(action="abstain", reason_code="guard_direct_override")

    question = policy_pkg.build_clarification_question(["payment_method"])
    assert "payment_method = null" in question
    assert policy_pkg.build_clarification_question([]) == policy_pkg.DEFAULT_CLARIFICATION_FALLBACK
