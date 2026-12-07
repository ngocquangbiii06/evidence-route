"""AST & runtime verification of the ``evidence_route.orchestrator`` core DAG and line budgets."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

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
from evidence_route.orchestrator.decomposer import extract_premises
from scripts._golden_common import BoundarySpies

REPO_ROOT = Path(__file__).resolve().parents[2]
ORCH_DIR = REPO_ROOT / "src" / "evidence_route" / "orchestrator"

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
TEMP_STUBS: frozenset[str] = frozenset(
    "anthropic_llm bi_normalize decomposer guard keyword_router legal_extract legal_query "
    "llm llm_router policy ratio_binding replay rules".split()
)
FORBIDDEN_UPWARD_PREFIXES: tuple[str, ...] = ("evidence_route.api", "eval")
CORE_LINE_CAP, MAX_FILE_LINES, MAX_FUNC_LINES = 3_230, 500, 80


def _iter_imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = "evidence_route.orchestrator"
                imports.extend(
                    [f"{base}.{node.module}"]
                    if node.module
                    else [f"{base}.{alias.name}" for alias in node.names]
                )
            elif node.module:
                imports.append(node.module)
    return imports


def _internal_core_edges(path: Path) -> set[str]:
    mod_name = path.stem
    edges: set[str] = set()
    for target in _iter_imported_modules(path):
        if target.startswith("evidence_route.orchestrator."):
            sub = target.removeprefix("evidence_route.orchestrator.").split(".")[0]
            if sub in ALLOWED_CORE_EDGES and sub != mod_name:
                edges.add(sub)
    return edges


def test_orchestrator_core_internal_dag_is_acyclic_and_no_upward_imports() -> None:
    """Core orchestrator modules obey the layered acyclic DAG with zero upward api/eval imports."""
    py_files = sorted(ORCH_DIR.glob("*.py"))
    actual = {p.stem for p in py_files}
    assert actual == set(ALLOWED_CORE_EDGES) | TEMP_STUBS

    graph: dict[str, set[str]] = {}
    for mod_name in sorted(ALLOWED_CORE_EDGES):
        path = ORCH_DIR / f"{mod_name}.py"
        for imported in _iter_imported_modules(path):
            assert not any(
                imported == prefix or imported.startswith(f"{prefix}.")
                for prefix in FORBIDDEN_UPWARD_PREFIXES
            ), f"{path.name} has forbidden upward import: {imported!r}"
        edges = _internal_core_edges(path)
        allowed = ALLOWED_CORE_EDGES[mod_name]
        assert edges <= allowed, (
            f"{path.name} imports unexpected core modules: {sorted(edges - allowed)}"
        )
        graph[mod_name] = edges

    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        assert node not in visiting, f"Cycle detected in orchestrator core DAG at {node!r}"
        if node in visited:
            return
        visiting.add(node)
        for nxt in graph[node]:
            _dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for node in graph:
        _dfs(node)


def test_orchestrator_core_line_and_function_budgets() -> None:
    """Core files <= 500L, functions <= 80L, total non-stub core <= 3,230L, stubs <= 25L."""
    total_core_lines = 0
    for mod_name in sorted(ALLOWED_CORE_EDGES):
        path = ORCH_DIR / f"{mod_name}.py"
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

    for stub_name in sorted(TEMP_STUBS):
        stub_lines = len((ORCH_DIR / f"{stub_name}.py").read_text(encoding="utf-8").splitlines())
        assert stub_lines <= 25, f"Temporary stub {stub_name}.py grew to {stub_lines} lines (> 25)"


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
