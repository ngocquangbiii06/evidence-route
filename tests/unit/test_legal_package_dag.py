"""Unit tests for legal/ leaf DAG invariants, cwd-independent loading, and MCP entrypoint."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from evidence_route.legal import (
    DEFAULT_LEGAL_CHUNKS_PATH,
    InMemoryLegalBackend,
    build_legal_subqueries,
    evaluate_legal_condition_polarity,
    extract_legal_spans,
    is_personal_case_query,
    normalize_polarity_query,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGAL_PKG_DIR = REPO_ROOT / "src" / "evidence_route" / "legal"
MCP_LEGAL_FILE = REPO_ROOT / "src" / "evidence_route" / "mcp_servers" / "legal.py"
STUB_QUERY_FILE = REPO_ROOT / "src" / "evidence_route" / "orchestrator" / "legal_query.py"
STUB_EXTRACT_FILE = REPO_ROOT / "src" / "evidence_route" / "orchestrator" / "legal_extract.py"

ALLOWED_INTERNAL_PREFIXES = (
    "evidence_route.contracts",
    "evidence_route.shared",
    "evidence_route.legal",
)
FORBIDDEN_TOP_LEVEL_PREFIXES = ("eval", "mcp")


def _collect_imported_modules(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    return modules


def test_legal_package_leaf_dag_has_no_upward_or_cross_domain_imports() -> None:
    py_files = sorted(LEGAL_PKG_DIR.rglob("*.py"))
    assert py_files, "Expected leaf modules under src/evidence_route/legal/"

    violations: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        for mod in _collect_imported_modules(py_file):
            if mod == "evidence_route" or mod.startswith("evidence_route."):
                if not any(
                    mod == prefix or mod.startswith(f"{prefix}.")
                    for prefix in ALLOWED_INTERNAL_PREFIXES
                ):
                    violations.append(f"{rel} imports disallowed internal module {mod!r}")
            elif any(
                mod == bad or mod.startswith(f"{bad}.") for bad in FORBIDDEN_TOP_LEVEL_PREFIXES
            ):
                violations.append(f"{rel} imports disallowed module {mod!r}")

    assert not violations, "\n".join(violations)


def test_legal_package_size_and_stub_budgets() -> None:
    for py_file in sorted(LEGAL_PKG_DIR.rglob("*.py")):
        line_count = len(py_file.read_text(encoding="utf-8").splitlines())
        assert line_count <= 500, f"{py_file.name} has {line_count} lines (> 500)"

    assert len(MCP_LEGAL_FILE.read_text(encoding="utf-8").splitlines()) <= 200
    assert len(STUB_QUERY_FILE.read_text(encoding="utf-8").splitlines()) <= 25
    assert len(STUB_EXTRACT_FILE.read_text(encoding="utf-8").splitlines()) <= 25


def test_legal_public_exports_and_reexport_stubs() -> None:
    import evidence_route.mcp_servers.legal as mcp_legal
    import evidence_route.orchestrator.legal_extract as stub_extract
    import evidence_route.orchestrator.legal_query as stub_query

    assert stub_query.build_legal_subqueries is build_legal_subqueries
    assert stub_extract.extract_legal_spans is extract_legal_spans
    assert stub_extract.evaluate_legal_condition_polarity is evaluate_legal_condition_polarity
    assert stub_extract.normalize_polarity_query is normalize_polarity_query
    assert "normalize_polarity_query" in getattr(stub_extract, "__all__", ())
    assert mcp_legal.is_personal_case_query is is_personal_case_query
    assert mcp_legal.InMemoryLegalBackend is InMemoryLegalBackend


@pytest.mark.anyio
async def test_default_legal_chunks_loading_is_cwd_independent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = (REPO_ROOT / "data" / "replay" / "legal_chunks.json").resolve()
    assert DEFAULT_LEGAL_CHUNKS_PATH.resolve() == expected
    assert DEFAULT_LEGAL_CHUNKS_PATH.is_file()

    monkeypatch.chdir(tmp_path)
    backend = InMemoryLegalBackend.from_json_file()
    passages = await backend.lookup("hạn mức giao dịch ví điện tử cá nhân một tháng", top_k=3)
    assert passages
    assert any("Điều 26" in p.ref for p in passages)


def test_mcp_legal_subprocess_entrypoint_from_other_cwd(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["PYTHONIOENCODING"] = "utf-8"

    help_proc = subprocess.run(
        [sys.executable, "-m", "evidence_route.mcp_servers.legal", "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--passages" in help_proc.stdout
    assert "--base-url" in help_proc.stdout

    smoke_code = (
        "import asyncio; "
        "from evidence_route.mcp_servers.legal import InMemoryLegalBackend, build_legal_server; "
        "backend = InMemoryLegalBackend.from_json_file(); "
        "server = build_legal_server(backend, default_run_id='run_cwd_test'); "
        "res = asyncio.run(backend.lookup('V76 Điều 26 hạn mức ví điện tử', top_k=2)); "
        "assert server.name == 'evidence-route-legal' and len(res) >= 1; "
        "print(res[0].ref)"
    )
    smoke_proc = subprocess.run(
        [sys.executable, "-c", smoke_code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )
    assert smoke_proc.returncode == 0, smoke_proc.stderr
    assert "V76:" in smoke_proc.stdout
