"""Shared pytest wiring: auto-mark ``slow`` tests and the layered-DAG checker for package tests."""

from __future__ import annotations

import graphlib
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_INTEGRATION_DIR = _TESTS_DIR / "integration"
_SLOW_FILES = frozenset(
    {
        "test_eval_runner.py",
        "test_quality_gates.py",
        "test_golden_check.py",
        "test_grade_golden.py",
        "test_replay_check.py",
    }
)
_SLOW_PREFIXES = ("test_v1_bridge_", "test_version_bridge")

DagChecker = Callable[[Mapping[str, set[str]], Mapping[str, set[str]], str], None]


def is_slow_test_file(path: Path) -> bool:
    """Integration suites and subprocess/worktree-heavy unit files are excluded from Check-fast."""
    if _INTEGRATION_DIR in path.resolve().parents:
        return True
    return path.name in _SLOW_FILES or path.name.startswith(_SLOW_PREFIXES)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if is_slow_test_file(Path(str(item.path))):
            item.add_marker(pytest.mark.slow)


def _reachable(edges: Mapping[str, set[str]], start: str) -> set[str]:
    seen: set[str] = set()
    stack = list(edges.get(start, ()))
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            stack.extend(edges.get(node, ()))
    return seen


def check_layered_dag(
    graph: Mapping[str, set[str]], allowed: Mapping[str, set[str]], label: str
) -> None:
    """Assert the intra-package import graph keeps its declared layering and has no cycle.

    ``graph`` holds every module found on disk; ``allowed`` declares the required modules and
    their permitted direct imports. Undeclared (new) modules are accepted provided the graph
    stays acyclic and no declared module transitively reaches a declared module outside the
    closure of its own allowlist (so a new module cannot smuggle an upward edge).
    """
    declared = set(allowed)
    missing = declared - set(graph)
    assert not missing, f"{label}: required modules missing: {sorted(missing)}"
    for mod, deps in graph.items():
        unknown = deps - set(graph)
        assert not unknown, f"{label}: {mod} imports unknown submodules {sorted(unknown)}"
        if mod in allowed:
            extra = (deps & declared) - allowed[mod]
            assert not extra, f"{label}: {mod} has disallowed internal edges {sorted(extra)}"
    try:
        tuple(graphlib.TopologicalSorter(graph).static_order())
    except graphlib.CycleError as exc:
        raise AssertionError(f"{label}: import cycle {exc.args[1]}") from exc
    for mod in declared:
        upward = (_reachable(graph, mod) & declared) - _reachable(allowed, mod)
        assert not upward, f"{label}: {mod} transitively reaches higher tier {sorted(upward)}"


@pytest.fixture
def assert_layered_dag() -> DagChecker:
    return check_layered_dag
