"""AST & runtime verification of the ``evidence_route.security`` mid-tier DAG and guard stub."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from evidence_route import security as security_pkg
from evidence_route.contracts import GuardVerdict
from evidence_route.orchestrator import guard as legacy_guard
from evidence_route.shared import tool_registry as shared_tool_registry
from evidence_route.shared import untrusted_text as shared_untrusted_text

REPO_ROOT = Path(__file__).resolve().parents[2]
SECURITY_DIR = REPO_ROOT / "src" / "evidence_route" / "security"
GUARD_STUB_PATH = REPO_ROOT / "src" / "evidence_route" / "orchestrator" / "guard.py"

ALLOWED_INTERNAL_PREFIXES = (
    "evidence_route.contracts",
    "evidence_route.shared",
    "evidence_route.security",
)
FORBIDDEN_DOMAINS = frozenset(
    {
        "orchestrator",
        "mcp_servers",
        "legal",
        "bi",
        "receipt",
        "llm",
        "rules",
        "routing",
        "planning",
        "policy",
        "api",
        "eval",
    }
)
ALLOWED_INTERNAL_EDGES: dict[str, set[str]] = {
    "dispatch": set(),
    "output_safety": {"dispatch"},
    "__init__": {"dispatch", "output_safety"},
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
                base = "evidence_route.security"
                if node.module:
                    imports.append(f"{base}.{node.module}")
                else:
                    imports.extend(f"{base}.{alias.name}" for alias in node.names)
            elif node.module:
                imports.append(node.module)
    return imports


def _internal_security_edges(path: Path) -> set[str]:
    mod_name = path.stem
    edges: set[str] = set()
    for target in _iter_imported_modules(path):
        if target.startswith("evidence_route.security."):
            sub = target.removeprefix("evidence_route.security.").split(".")[0]
            if sub != mod_name:
                edges.add(sub)
        elif target == "evidence_route.security":
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "evidence_route.security":
                    for alias in node.names:
                        if alias.name in ALLOWED_INTERNAL_EDGES and alias.name != mod_name:
                            edges.add(alias.name)
    return edges


def test_security_package_obeys_mid_tier_dag_imports() -> None:
    """Every ``security/`` module imports only stdlib, contracts, shared, and security.*."""
    py_files = sorted(SECURITY_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules under src/evidence_route/security/"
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


def test_security_internal_dag_is_acyclic_and_layered() -> None:
    """Internal ``evidence_route.security`` imports match the layered DAG with zero cycles."""
    py_files = sorted(SECURITY_DIR.glob("*.py"))
    actual_modules = {p.stem for p in py_files}
    assert actual_modules == set(ALLOWED_INTERNAL_EDGES), (
        f"Unexpected security modules: {sorted(actual_modules)}"
    )

    graph: dict[str, set[str]] = {}
    for path in py_files:
        edges = _internal_security_edges(path)
        allowed = ALLOWED_INTERNAL_EDGES[path.stem]
        assert edges <= allowed, (
            f"{path.name} imports unexpected security submodules: {sorted(edges - allowed)}"
        )
        graph[path.stem] = edges

    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        assert node not in visiting, f"Cycle detected in security DAG at {node!r}"
        if node in visited:
            return
        visiting.add(node)
        for nxt in graph[node]:
            _dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for module in graph:
        _dfs(module)


def test_security_modules_and_guard_stub_within_line_budgets() -> None:
    """Guard stub stays <= 25 lines and security package + stub stays <= 650 lines."""
    stub_lines = len(GUARD_STUB_PATH.read_text(encoding="utf-8").splitlines())
    assert stub_lines <= 25, f"orchestrator/guard.py stub is {stub_lines} lines (> 25)"

    total_lines = stub_lines
    for path in sorted(SECURITY_DIR.rglob("*.py")):
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= 500, f"{path.name} is {line_count} lines (> 500)"
        total_lines += line_count
    assert total_lines <= 650, f"security/** + guard stub is {total_lines} lines (> 650)"


def test_guard_stub_preserves_symbol_identity_for_boundary_spies() -> None:
    """Legacy ``orchestrator.guard`` stub re-exports identical objects from ``security``."""
    for name in security_pkg.__all__:
        assert hasattr(legacy_guard, name), f"Missing {name!r} on orchestrator.guard"
        assert getattr(legacy_guard, name) is getattr(security_pkg, name), (
            f"Identity mismatch for {name!r} between orchestrator.guard and security"
        )

    for shared_name in (
        "inspect_untrusted_text",
        "normalize_untrusted_text",
        "extract_tainted_snippets",
    ):
        assert getattr(security_pkg, shared_name) is getattr(shared_untrusted_text, shared_name)

    for reg_name in ("ALLOWED_TOOLS", "LIVE_OPT_IN_TOOLS", "TOOL_TO_AGENT"):
        assert getattr(security_pkg, reg_name) is getattr(shared_tool_registry, reg_name)


def test_security_public_entrypoints_smoke() -> None:
    """Direct ``evidence_route.security`` calls match expected Layer 0-3 semantics."""
    sanitized, verdict = security_pkg.inspect_and_normalize_query("Doanh thu Q1/2025?")
    assert sanitized == "Doanh thu Q1/2025?"
    assert verdict.decision == "allow"

    allowed, reason, next_verdict = security_pkg.check_tool_dispatch(
        GuardVerdict(),
        tool="receipt_get",
        args={"receipt_id": "r0001"},
        attached_receipt_ids=("r0001",),
    )
    assert allowed is True
    assert reason is None
    assert next_verdict.blocked_tool_attempts == 0

    leak_verdict = security_pkg.check_output_safety(raw_assistant_texts=["ER-CANARY-999"])
    assert leak_verdict.decision == "block"
    assert leak_verdict.output_leak_detected is True
