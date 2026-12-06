"""Unit tests for evidence_route.shared.tool_registry and leaf-DAG boundaries."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from evidence_route.shared.tool_registry import (
    AGENT_ALLOWED_TOOLS,
    ALLOWED_TOOLS,
    BI_ALLOWED_TOOLS,
    LIVE_OPT_IN_TOOLS,
    SPECIALIST_AGENTS,
    TOOL_TO_AGENT,
)


def test_tool_registry_invariants() -> None:
    assert SPECIALIST_AGENTS == frozenset({"legal", "bi", "receipt"})
    assert set(AGENT_ALLOWED_TOOLS.keys()) == SPECIALIST_AGENTS
    assert AGENT_ALLOWED_TOOLS["bi"] == BI_ALLOWED_TOOLS
    union_tools = set().union(*AGENT_ALLOWED_TOOLS.values())
    assert union_tools == set(ALLOWED_TOOLS)
    assert LIVE_OPT_IN_TOOLS == frozenset({"receipt_extract_image"})
    for tool in ALLOWED_TOOLS | LIVE_OPT_IN_TOOLS:
        assert tool in TOOL_TO_AGENT
        assert TOOL_TO_AGENT[tool] in SPECIALIST_AGENTS


def test_shared_package_respects_leaf_dag_boundary() -> None:
    shared_dir = Path(__file__).resolve().parents[2] / "src" / "evidence_route" / "shared"
    allowed_top = set(sys.stdlib_module_names) | {"pydantic", "evidence_route"}
    allowed_er = ("evidence_route.contracts", "evidence_route.shared")
    for py_file in sorted(shared_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top in allowed_top, f"Forbidden import {alias.name} in {py_file.name}"
                    if top == "evidence_route":
                        assert alias.name in allowed_er or alias.name.startswith(
                            tuple(f"{p}." for p in allowed_er)
                        ), f"Forbidden internal import {alias.name} in {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                assert top in allowed_top, f"Forbidden import {node.module} in {py_file.name}"
                if top == "evidence_route":
                    assert node.module in allowed_er or node.module.startswith(
                        tuple(f"{p}." for p in allowed_er)
                    ), f"Forbidden internal import {node.module} in {py_file.name}"
