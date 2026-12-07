"""Leaf DAG, stub compatibility, and cwd-independent BI demo fixture tests (W2a-2 / T17)."""

from __future__ import annotations

import ast
import asyncio
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

import mcp
import pytest

from evidence_route import bi
from evidence_route.bi.demo_server import _default_bi_demo_dir, build_bi_demo_server, call_bi_tool
from evidence_route.contracts import ToolResult

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BI_PKG_DIR = _REPO_ROOT / "src" / "evidence_route" / "bi"
_ORCH_DIR = _REPO_ROOT / "src" / "evidence_route" / "orchestrator"

_ALLOWED_INTERNAL_ROOTS = frozenset(
    {
        "evidence_route.contracts",
        "evidence_route.shared",
        "evidence_route.bi",
    }
)
_ALLOWED_THIRD_PARTY_ROOTS = frozenset(
    {
        "bi_analyst",
        "evidence_bi_analyst",
        "mcp",
        "pandas",
        "pydantic",
    }
)
_FORBIDDEN_DOMAINS = frozenset(
    {
        "orchestrator",
        "mcp_servers",
        "rules",
        "decomposer",
        "planning",
        "engine",
        "single_agent",
        "api",
        "eval",
        "legal",
        "receipt",
        "llm",
        "security",
        "routing",
        "policy",
    }
)


def _iter_imported_modules(tree: ast.AST) -> list[str]:
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports are disallowed inside bi/."
            if node.module:
                modules.append(node.module)
    return modules


def test_bi_package_is_flat_and_obeys_leaf_dag() -> None:
    """Every file under src/evidence_route/bi/ stays flat and imports only leaf dependencies."""
    py_files = sorted(_BI_PKG_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules under src/evidence_route/bi/."

    stdlib_names = sys.stdlib_module_names
    for py_file in py_files:
        assert py_file.parent == _BI_PKG_DIR, (
            f"{py_file} must live flat under bi/ so Path(__file__).parents[3] stays repo root."
        )
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for mod in _iter_imported_modules(tree):
            top = mod.split(".", 1)[0]
            if top == "evidence_route":
                parts = mod.split(".")
                assert len(parts) >= 2
                prefix = f"{parts[0]}.{parts[1]}"
                assert prefix in _ALLOWED_INTERNAL_ROOTS, (
                    f"{py_file.name} imports forbidden internal package: {mod}"
                )
                assert parts[1] not in _FORBIDDEN_DOMAINS
            else:
                assert top in stdlib_names or top in _ALLOWED_THIRD_PARTY_ROOTS, (
                    f"{py_file.name} imports unexpected module: {mod}"
                )
                assert top not in _FORBIDDEN_DOMAINS


def test_bi_orchestrator_stubs_are_deleted_and_exports_canonical() -> None:
    """Both legacy BI orchestrator stubs are deleted and canonical exports live on ``bi``."""
    for stub_name in ("bi_normalize.py", "ratio_binding.py"):
        assert not (_ORCH_DIR / stub_name).exists(), f"{stub_name} stub must be deleted"

    expected = {
        "BI_ALLOWED_TOOLS",
        "BI_SOURCE_VERSION",
        "RatioBindingResult",
        "RatioBindingStatus",
        "RatioDenominatorSpec",
        "bind_ratio_denominator",
        "build_bi_demo_server",
        "call_bi_tool",
        "extract_mcp_payload",
        "extract_ratio_denominator_spec",
        "normalize_bi_result",
    }
    assert expected <= set(bi.__all__)
    for symbol in expected:
        assert hasattr(bi, symbol)


@pytest.mark.parametrize("use_system_temp", [False, True])
def test_bi_demo_server_loads_fixtures_from_arbitrary_cwd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    use_system_temp: bool,
) -> None:
    """T17: _default_bi_demo_dir() and build_bi_demo_server() work when cwd is outside repo."""
    foreign_cwd = Path(tempfile.gettempdir()) if use_system_temp else tmp_path
    assert not (foreign_cwd / "configs" / "bi_demo").exists()
    monkeypatch.chdir(foreign_cwd)

    expected_dir = _REPO_ROOT / "configs" / "bi_demo"
    assert _default_bi_demo_dir() == expected_dir
    assert expected_dir.is_dir()

    async def _run() -> ToolResult:
        async with mcp.Client(build_bi_demo_server()) as client:
            return await call_bi_tool(client, "describe_dataset", {}, run_id="run_bi_cwd_test")

    result = asyncio.run(_run())
    assert result.status == "ok"
    assert result.evidence
    assert result.evidence[0].evidence_id.startswith("EV_BI_desc_")
    assert isinstance(result.evidence[0].value, Decimal)
    assert result.evidence[0].value > 0
