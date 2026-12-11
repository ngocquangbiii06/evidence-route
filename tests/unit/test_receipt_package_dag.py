"""Leaf DAG, thin MCP server, subprocess entrypoint, and cwd fixture tests (W2a-3)."""

from __future__ import annotations

import ast
import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import mcp
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

from evidence_route import receipt as receipt_pkg
from evidence_route.contracts import ToolResult
from evidence_route.mcp_servers import receipt as mcp_receipt
from evidence_route.receipt import default_fixtures_dir

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RECEIPT_PKG_DIR = _REPO_ROOT / "src" / "evidence_route" / "receipt"
_MCP_DIR = _REPO_ROOT / "src" / "evidence_route" / "mcp_servers"

_ALLOWED_INTERNAL_ROOTS = frozenset(
    {"evidence_route.contracts", "evidence_route.shared", "evidence_route.receipt"}
)
_ALLOWED_THIRD_PARTY_ROOTS = frozenset(
    {"cv2", "httpx", "numpy", "onnxruntime", "PIL", "pydantic", "rapidocr", "vireceipt"}
)
_ALLOWED_INTERNAL_EDGES: dict[str, set[str]] = {
    "fields": set(),
    "ocr_contracts": set(),
    "ocr_engine": {"ocr_contracts"},
    "ocr_grounding": {"fields", "ocr_contracts"},
    "verify": {"fields", "ocr_contracts"},
    "ocr_pipeline": {"fields", "ocr_contracts", "ocr_engine", "ocr_grounding", "verify"},
    "__init__": {
        "fields",
        "ocr_contracts",
        "ocr_engine",
        "ocr_grounding",
        "verify",
        "ocr_pipeline",
    },
}


def _parse_tool_result(call_res: Any) -> ToolResult:
    assert call_res.is_error is False
    first = call_res.content[0]
    assert isinstance(first, TextContent)
    return ToolResult.model_validate(json.loads(first.text))


def _iter_imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"Relative import disallowed in {path.name}."
            if node.module:
                modules.append(node.module)
    return modules


def test_receipt_package_is_flat_and_obeys_leaf_dag() -> None:
    """Every module under src/evidence_route/receipt/ is flat and obeys the leaf DAG."""
    py_files = sorted(_RECEIPT_PKG_DIR.rglob("*.py"))
    assert (
        {"fields", "verify", "ocr_contracts", "__init__"}
        <= {p.stem for p in py_files}
        <= set(_ALLOWED_INTERNAL_EDGES)
    )
    stdlib = sys.stdlib_module_names

    for py_file in py_files:
        assert py_file.parent == _RECEIPT_PKG_DIR, (
            f"{py_file} must stay flat under receipt/ so Path(__file__).parents[3] is repo root."
        )
        internal_edges: set[str] = set()
        for mod in _iter_imported_modules(py_file):
            top = mod.split(".", 1)[0]
            if top == "evidence_route":
                parts = mod.split(".")
                prefix = f"{parts[0]}.{parts[1]}"
                assert prefix in _ALLOWED_INTERNAL_ROOTS, (
                    f"{py_file.name} imports forbidden internal package: {mod}"
                )
                if prefix == "evidence_route.receipt" and len(parts) >= 3:
                    internal_edges.add(parts[2])
            else:
                assert top in stdlib or top in _ALLOWED_THIRD_PARTY_ROOTS, (
                    f"{py_file.name} imports unexpected module: {mod}"
                )
        disallowed = internal_edges - _ALLOWED_INTERNAL_EDGES[py_file.stem]
        assert not disallowed, f"receipt/{py_file.name} has disallowed sibling edges: {disallowed}"


def test_mcp_receipt_entrypoints_are_thin_orchestrator_free_and_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mcp_servers/receipt.py stays thin, receipt_fields stub is deleted, and verify wraps."""
    mcp_receipt_lines = len((_MCP_DIR / "receipt.py").read_text(encoding="utf-8").splitlines())
    assert mcp_receipt_lines <= 240, f"mcp_servers/receipt.py exceeded: {mcp_receipt_lines} > 240"
    assert not (_MCP_DIR / "receipt_fields.py").exists(), "receipt_fields.py stub must be deleted"

    pkg_lines = sum(
        len(p.read_text(encoding="utf-8").splitlines())
        for p in sorted(_RECEIPT_PKG_DIR.glob("*.py"))
    )
    assert pkg_lines <= 2_380, f"receipt/ package budget exceeded: {pkg_lines} > 2380"
    total_lines = pkg_lines + mcp_receipt_lines
    assert total_lines <= 2_620, f"Receipt domain budget exceeded: {total_lines} > 2620"

    for mod in _iter_imported_modules(_MCP_DIR / "receipt.py"):
        assert not mod.startswith("evidence_route.orchestrator"), (
            f"receipt.py must not import from orchestrator: {mod}"
        )

    for sym in (
        "ReceiptFieldCheckResult",
        "check_receipt_ocr_fields",
        "sanitize_receipt_display_field",
    ):
        assert hasattr(receipt_pkg, sym)
        assert not hasattr(mcp_receipt, sym), f"unused re-export {sym!r} should be removed"

    calls: list[str] = []
    real_verify = mcp_receipt.verify_receipt

    def _spy_verify(payload: Any, ocr_text: str | None = None) -> Any:
        calls.append("called")
        return real_verify(payload, ocr_text=ocr_text)

    monkeypatch.setattr(mcp_receipt, "verify_receipt", _spy_verify)

    async def _call_server() -> ToolResult:
        async with mcp.Client(mcp_receipt.build_receipt_server()) as client:
            return _parse_tool_result(
                await client.call_tool("receipt_get", {"receipt_id": "r0001"})
            )

    tool_result = asyncio.run(_call_server())
    assert tool_result.status == "ok"
    assert calls == ["called"]


def test_receipt_mcp_server_subprocess_stdio_entrypoint() -> None:
    """Running python -m evidence_route.mcp_servers.receipt works over CLI and stdio MCP."""
    help_proc = subprocess.run(
        [sys.executable, "-m", "evidence_route.mcp_servers.receipt", "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert help_proc.returncode == 0
    assert "--fixtures-dir" in help_proc.stdout

    async def _roundtrip() -> tuple[list[str], ToolResult]:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "evidence_route.mcp_servers.receipt", "--default-run-id", "run_subproc"],
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                listed = await session.list_tools()
                names = [tool.name for tool in listed.tools]
                call_res = await session.call_tool("receipt_get", {"receipt_id": "r0001"})
                return names, _parse_tool_result(call_res)

    tool_names, result = asyncio.run(_roundtrip())
    assert tool_names == ["receipt_get"]
    assert result.status == "ok"
    assert result.data["total"] == 120000000
    assert all(ev.run_id == "run_subproc" for ev in result.evidence)


@pytest.mark.parametrize("use_system_temp", [False, True])
def test_receipt_server_loads_default_fixtures_from_arbitrary_cwd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    use_system_temp: bool,
) -> None:
    """default_fixtures_dir() and build_receipt_server() work when cwd is outside the repo."""
    foreign_cwd = Path(tempfile.gettempdir()) if use_system_temp else tmp_path
    assert not (foreign_cwd / "data" / "receipts").exists()
    monkeypatch.chdir(foreign_cwd)

    expected_dir = _REPO_ROOT / "data" / "receipts"
    assert default_fixtures_dir() == expected_dir
    assert expected_dir.is_dir()

    async def _call_server() -> ToolResult:
        async with mcp.Client(mcp_receipt.build_receipt_server()) as client:
            return _parse_tool_result(
                await client.call_tool("receipt_get", {"receipt_id": "r0001"})
            )

    result = asyncio.run(_call_server())
    assert result.status == "ok"
    assert result.data["total"] == 120000000
