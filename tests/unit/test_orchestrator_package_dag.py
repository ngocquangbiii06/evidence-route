"""AST & runtime verification of the ``evidence_route.orchestrator`` core DAG and line budgets."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from conftest import DagChecker

from evidence_route import orchestrator as orch_pkg
from evidence_route.contracts import ExecutionPlan, SubTask, ToolResult
from evidence_route.orchestrator import (
    engine,
    mcp_pool,
    result_select,
    runtime,
    single_agent,
    single_agent_tools,
    verifier,
    verify_pipeline,
)
from evidence_route.planning import extract_premises
from scripts._golden_common import BoundarySpies

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "src" / "evidence_route"
ORCH_DIR = PKG_ROOT / "orchestrator"

ALLOWED_CORE_EDGES: dict[str, set[str]] = {
    "mcp_pool": set(),
    "verifier": set(),
    "result_select": set(),
    "runtime": {"mcp_pool"},
    "single_agent_tools": {"mcp_pool"},
    "verify_pipeline": {"result_select", "verifier"},
    "engine": {"mcp_pool", "runtime", "result_select", "verify_pipeline"},
    "single_agent": {"mcp_pool", "runtime", "single_agent_tools", "verify_pipeline"},
    "__init__": {"engine", "mcp_pool", "runtime", "single_agent", "verifier", "verify_pipeline"},
}
DELETED_ORCHESTRATOR_STUBS: frozenset[str] = frozenset(
    "anthropic_llm bi_normalize decomposer guard keyword_router legal_extract legal_query "
    "llm llm_router policy ratio_binding replay rules".split()
)
PACKAGE_DAG_ALLOWED_DEPS: dict[str, frozenset[str]] = {
    "contracts": frozenset(),
    "ablation": frozenset({"contracts"}),
    "shared": frozenset({"contracts"}),
    "audit": frozenset({"contracts", "shared"}),
    "reconciliation": frozenset({"contracts", "shared"}),
    "approval": frozenset({"contracts", "shared", "audit", "reconciliation"}),
    "legal": frozenset({"contracts", "shared"}),
    "bi": frozenset({"contracts", "shared"}),
    "receipt": frozenset({"contracts", "shared"}),
    "llm": frozenset({"contracts", "shared"}),
    "rules": frozenset({"contracts", "shared", "legal", "bi", "receipt", "llm"}),
    "policy": frozenset({"contracts", "shared", "legal", "bi", "receipt", "llm"}),
    "security": frozenset({"contracts", "shared", "legal", "bi", "receipt", "llm"}),
    "routing": frozenset({"contracts", "shared", "legal", "bi", "receipt", "llm", "security"}),
    "planning": frozenset(
        {"contracts", "shared", "legal", "bi", "receipt", "llm", "security", "routing"}
    ),
    "mcp_servers": frozenset({"contracts", "shared", "legal", "bi", "receipt", "llm"}),
    "orchestrator": frozenset(
        {
            "ablation",
            "contracts",
            "shared",
            "audit",
            "approval",
            "legal",
            "bi",
            "receipt",
            "llm",
            "rules",
            "policy",
            "security",
            "routing",
            "planning",
            "mcp_servers",
        }
    ),
    "api": frozenset(
        {
            "contracts",
            "shared",
            "audit",
            "reconciliation",
            "approval",
            "legal",
            "bi",
            "receipt",
            "llm",
            "rules",
            "policy",
            "security",
            "routing",
            "planning",
            "mcp_servers",
            "orchestrator",
        }
    ),
}
FORBIDDEN_UPWARD_PREFIXES: tuple[str, ...] = ("evidence_route.api", "eval")
CORE_LINE_CAP, MAX_FILE_LINES, MAX_FUNC_LINES = 3_640, 500, 80


def _iter_imported_modules(
    path: Path, *, base_pkg: str = "evidence_route.orchestrator"
) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                parts = base_pkg.split(".")
                base = ".".join(parts[: max(1, len(parts) - (node.level - 1))])
                imports.extend(
                    [f"{base}.{node.module}"]
                    if node.module
                    else [f"{base}.{alias.name}" for alias in node.names]
                )
            elif node.module:
                imports.append(node.module)
                if node.module in {"evidence_route", base_pkg}:
                    imports.extend(f"{node.module}.{alias.name}" for alias in node.names)
    return imports


def _internal_core_edges(path: Path, modules: set[str]) -> set[str]:
    mod_name = path.stem
    edges: set[str] = set()
    for target in _iter_imported_modules(path):
        if target.startswith("evidence_route.orchestrator."):
            sub = target.removeprefix("evidence_route.orchestrator.").split(".")[0]
            if sub in modules and sub != mod_name:
                edges.add(sub)
    return edges


def test_package_imports_create_dag_edges(tmp_path: Path) -> None:
    path = tmp_path / "example.py"
    path.write_text(
        "from evidence_route.orchestrator import result_select as select, runtime\n"
        "from evidence_route import api as web\n",
        encoding="utf-8",
    )
    assert _internal_core_edges(path, set(ALLOWED_CORE_EDGES)) == {"result_select", "runtime"}
    assert "evidence_route.api" in _iter_imported_modules(path)


def test_orchestrator_core_internal_dag_is_acyclic_and_no_upward_imports(
    assert_layered_dag: DagChecker,
) -> None:
    """Core orchestrator modules obey the layered acyclic DAG with all 14 legacy stubs deleted."""
    py_files = sorted(ORCH_DIR.glob("*.py"))
    actual = {p.stem for p in py_files}
    for stub_name in sorted(DELETED_ORCHESTRATOR_STUBS):
        assert not (ORCH_DIR / f"{stub_name}.py").exists(), (
            f"Deleted orchestrator stub still exists: {stub_name}.py"
        )
    assert not (PKG_ROOT / "mcp_servers" / "receipt_fields.py").exists()

    graph: dict[str, set[str]] = {}
    for mod_name in sorted(actual):
        path = ORCH_DIR / f"{mod_name}.py"
        for imported in _iter_imported_modules(path):
            assert not any(
                imported == prefix or imported.startswith(f"{prefix}.")
                for prefix in FORBIDDEN_UPWARD_PREFIXES
            ), f"{path.name} has forbidden upward import: {imported!r}"
        graph[mod_name] = _internal_core_edges(path, actual)
    assert_layered_dag(graph, ALLOWED_CORE_EDGES, "orchestrator")


def test_orchestrator_core_line_and_function_budgets() -> None:
    """Core files <= 500 lines, functions <= 80 lines, total core <= 3,640 lines."""
    total_core_lines = 0
    for path in sorted(ORCH_DIR.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        line_count = len(text.splitlines())
        assert line_count <= MAX_FILE_LINES, f"{path.name} is {line_count} lines (> 500)"
        total_core_lines += line_count
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                size = (node.end_lineno or node.lineno) - node.lineno + 1
                assert size <= MAX_FUNC_LINES, (
                    f"{path.name}:{node.lineno} {node.name}() is {size} lines (> 80)"
                )
    assert total_core_lines <= CORE_LINE_CAP, (
        f"Non-stub orchestrator core total is {total_core_lines} lines (> {CORE_LINE_CAP})"
    )


def test_full_evidence_route_package_dag_is_strictly_one_way() -> None:
    """Full ``src/evidence_route/`` package graph is a strict one-way DAG with zero cycles."""
    pkg_dirs = {p.name for p in PKG_ROOT.iterdir() if p.is_dir() and not p.name.startswith("__")}
    expected_pkgs = set(PACKAGE_DAG_ALLOWED_DEPS)
    assert pkg_dirs == expected_pkgs, f"Unexpected packages: {sorted(pkg_dirs ^ expected_pkgs)}"
    graph: dict[str, set[str]] = {pkg: set() for pkg in pkg_dirs}
    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = path.relative_to(PKG_ROOT)
        if len(rel.parts) < 2 or rel.parts[0] not in pkg_dirs:
            continue
        src_pkg = rel.parts[0]
        for imported in _iter_imported_modules(path, base_pkg=f"evidence_route.{src_pkg}"):
            assert imported != "eval" and not imported.startswith("eval."), (
                f"{rel.as_posix()} imports eval module: {imported!r}"
            )
            if imported.startswith("evidence_route."):
                dst_pkg = imported.split(".")[1]
                if dst_pkg != src_pkg and dst_pkg in pkg_dirs:
                    assert dst_pkg in PACKAGE_DAG_ALLOWED_DEPS[src_pkg], (
                        f"Disallowed package edge {src_pkg} -> {dst_pkg} in {rel.as_posix()}"
                    )
                    graph[src_pkg].add(dst_pkg)

    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        assert node not in visiting, f"Cycle detected in src/evidence_route package DAG at {node!r}"
        if node in visited:
            return
        visiting.add(node)
        for nxt in graph[node]:
            _dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for pkg in sorted(graph):
        _dfs(pkg)


def test_orchestrator_reexports_and_package_facade_identity() -> None:
    """Package facade and backward-compatible re-exports preserve exact object identity."""
    assert orch_pkg.OrchestratorEngine is engine.OrchestratorEngine
    assert orch_pkg.SingleAgentRunner is single_agent.SingleAgentRunner
    assert orch_pkg.MCPToolPool is mcp_pool.MCPToolPool
    assert orch_pkg.EngineRunResult is runtime.EngineRunResult
    assert orch_pkg.TraceCollector is runtime.TraceCollector
    assert orch_pkg.build_default_mcp_pool is runtime.build_default_mcp_pool
    assert orch_pkg.evaluate_rules_and_verify is verify_pipeline.evaluate_rules_and_verify
    assert orch_pkg.verify_and_finalize is verifier.verify_and_finalize
    assert engine.evaluate_rules_and_verify is verify_pipeline.evaluate_rules_and_verify
    assert engine._topological_waves is result_select._topological_waves
    assert single_agent.SINGLE_AGENT_TOOL_SCHEMAS is single_agent_tools.SINGLE_AGENT_TOOL_SCHEMAS
    assert single_agent.SINGLE_AGENT_SYSTEM_PROMPT is single_agent_tools.SINGLE_AGENT_SYSTEM_PROMPT
    assert single_agent.SINGLE_AGENT_TOOL_TO_AGENT is single_agent_tools.SINGLE_AGENT_TOOL_TO_AGENT


def test_boundary_spies_observes_verify_pipeline_policy_and_guard() -> None:
    """BoundarySpies observes decide_policy and check_output_safety inside verify_pipeline."""
    premises = extract_premises("Cho biết quy định hạn mức ví điện tử.", attached_receipt_ids=())
    with BoundarySpies() as spies:
        resp, evidence, outcomes = verify_pipeline.evaluate_rules_and_verify(
            run_id="run_dag_spy",
            trace_id="trace_dag_spy",
            query="Cho biết quy định hạn mức ví điện tử.",
            premises=premises,
            subtask_results={},
            tool_invocations=[],
            planned_agents=frozenset(),
        )
    assert resp.status == "abstained"
    assert evidence == []
    assert outcomes == []
    assert [entry["point"] for entry in spies.policy] == ["decide_policy"]
    assert any(entry["point"] == "check_output_safety" for entry in spies.guard)


def test_single_agent_schemas_and_result_select_invariants() -> None:
    """Single-agent tool schema structure and result_select wave/BI selectors hold invariants."""
    names = [schema["function"]["name"] for schema in single_agent_tools.SINGLE_AGENT_TOOL_SCHEMAS]
    assert names == [
        "legal_lookup",
        "describe_dataset",
        "aggregate_metric",
        "compare_periods",
        "breakdown_change",
        "receipt_get",
    ]
    assert (
        "required" not in single_agent_tools.SINGLE_AGENT_TOOL_SCHEMAS[1]["function"]["parameters"]
    )

    cyclic = ExecutionPlan.model_construct(
        intent="cycle",
        subtasks=[
            SubTask(subtask_id="a", agent="bi", tool="describe_dataset", args={}, depends_on=["b"]),
            SubTask(subtask_id="b", agent="bi", tool="describe_dataset", args={}, depends_on=["a"]),
        ],
    )
    with pytest.raises(ValueError, match="cyclic"):
        result_select._topological_waves(cyclic)

    annual = ToolResult(status="ok", evidence=[], data={}, warnings=[])
    filtered_q1 = ToolResult(status="ok", evidence=[], data={}, warnings=[])
    inv = [
        ("aggregate_metric", {"start": "2025-01-01", "end": "2026-01-01"}, annual),
        (
            "aggregate_metric",
            {"start": "2025-01-01", "end": "2025-04-01", "filters": {"Channel": ["App"]}},
            filtered_q1,
        ),
    ]
    assert result_select._select_segment_bi_result(inv, annual_result=annual) is filtered_q1
