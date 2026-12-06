"""AST & runtime verification of the ``evidence_route.llm`` leaf package DAG and stubs."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from evidence_route import llm as llm_pkg
from evidence_route.llm.base import parse_retry_after
from evidence_route.llm.openai_parsers import _parse_openai_response, _parse_openai_tool_calls
from evidence_route.orchestrator import anthropic_llm as legacy_anthropic
from evidence_route.orchestrator import llm as legacy_llm
from evidence_route.orchestrator import replay as legacy_replay

REPO_ROOT = Path(__file__).resolve().parents[2]
LLM_DIR = REPO_ROOT / "src" / "evidence_route" / "llm"
ORCH_DIR = REPO_ROOT / "src" / "evidence_route" / "orchestrator"

ALLOWED_THIRD_PARTY = frozenset({"anthropic", "anyio", "httpx", "pydantic"})
ALLOWED_INTERNAL_PREFIXES = (
    "evidence_route.contracts",
    "evidence_route.shared",
    "evidence_route.llm",
)
ALLOWED_INTERNAL_EDGES: dict[str, set[str]] = {
    "replay": set(),
    "base": {"replay"},
    "openai_parsers": {"replay", "base"},
    "openai_compat": {"replay", "base", "openai_parsers"},
    "anthropic": {"replay", "base"},
    "factory": {"replay", "base", "openai_compat", "anthropic"},
    "__init__": {"replay", "base", "openai_compat", "anthropic", "factory"},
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
            if node.level > 0:
                base = "evidence_route.llm"
                target = f"{base}.{node.module}" if node.module else base
                if node.module:
                    imports.append((target, in_func))
                else:
                    for alias in node.names:
                        imports.append((f"{base}.{alias.name}", in_func))
            elif node.module:
                imports.append((node.module, in_func))
        next_in_func = in_func or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for child in ast.iter_child_nodes(node):
            _visit(child, next_in_func)

    _visit(tree, False)
    return imports


def _internal_llm_edges(path: Path) -> set[str]:
    mod_name = path.stem
    edges: set[str] = set()
    for target, _ in _iter_imported_modules(path):
        if target == "evidence_route.llm":
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and node.module == "evidence_route.llm":
                    for alias in node.names:
                        if alias.name in ALLOWED_INTERNAL_EDGES and alias.name != mod_name:
                            edges.add(alias.name)
        elif target.startswith("evidence_route.llm."):
            sub = target.removeprefix("evidence_route.llm.").split(".")[0]
            if sub != mod_name:
                edges.add(sub)
    return edges


def test_llm_package_leaf_dag_imports() -> None:
    """Every module in ``src/evidence_route/llm/`` obeys the strict leaf DAG invariant."""
    py_files = sorted(LLM_DIR.glob("*.py"))
    assert py_files, "Expected Python modules under src/evidence_route/llm/"
    stdlib = sys.stdlib_module_names

    for path in py_files:
        for mod, _ in _iter_imported_modules(path):
            top = mod.split(".")[0]
            if top in stdlib or top in ALLOWED_THIRD_PARTY:
                continue
            assert any(
                mod == prefix or mod.startswith(f"{prefix}.")
                for prefix in ALLOWED_INTERNAL_PREFIXES
            ), f"{path.name} has forbidden non-leaf import: {mod!r}"


def test_llm_internal_dag_is_acyclic_and_layered() -> None:
    """Internal ``evidence_route.llm`` graph matches the layered DAG with zero cycles."""
    py_files = sorted(LLM_DIR.glob("*.py"))
    graph: dict[str, set[str]] = {}
    for path in py_files:
        mod = path.stem
        assert mod in ALLOWED_INTERNAL_EDGES, f"Unexpected llm module: {mod!r}"
        edges = _internal_llm_edges(path)
        disallowed = edges - ALLOWED_INTERNAL_EDGES[mod]
        assert not disallowed, f"llm/{path.name} has disallowed internal imports: {disallowed}"
        graph[mod] = edges

    # Explicit cycle cut checks: anthropic must never touch openai_* or factory.
    assert "openai_compat" not in graph["anthropic"]
    assert "openai_parsers" not in graph["anthropic"]
    assert "factory" not in graph["anthropic"]

    # Factory must not rely on function-local lazy imports of evidence_route.llm.*.
    factory_lazy = [
        mod
        for mod, is_local in _iter_imported_modules(LLM_DIR / "factory.py")
        if is_local and mod.startswith("evidence_route.")
    ]
    assert not factory_lazy, f"llm/factory.py still has lazy internal imports: {factory_lazy}"

    # Full DFS cycle detection across the internal graph.
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        assert node not in visiting, f"Cycle detected in evidence_route.llm at {node!r}"
        if node in visited:
            return
        visiting.add(node)
        for nxt in graph.get(node, ()):
            _dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for node in graph:
        _dfs(node)


def test_orchestrator_llm_stubs_size_and_identity() -> None:
    """Legacy orchestrator LLM/replay stubs stay <= 25 lines and preserve object identity."""
    for stub_name in ("llm.py", "anthropic_llm.py", "replay.py"):
        lines = (ORCH_DIR / stub_name).read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 25, (
            f"orchestrator/{stub_name} exceeded 25-line stub cap ({len(lines)})"
        )

    llm_syms = (
        "DEFAULT_DATA_VERSION DEFAULT_PROMPT_VERSION LOCKED_TEMPERATURE LLMClientError "
        "LLMRateLimitError OpenAICompatLLMClient ReplayCacheMissError ReplayLLMClient "
        "TokenBucketPacer build_default_llm_client compute_llm_cache_key parse_retry_after "
        "resolve_llm_api_key resolve_llm_provider scrub_replay_payload scrub_secrets"
    ).split()
    for sym in llm_syms:
        assert getattr(legacy_llm, sym) is getattr(llm_pkg, sym)

    anthropic_syms = (
        "ANTHROPIC_DEFAULT_EFFORT ANTHROPIC_DEFAULT_MAX_TOKENS ANTHROPIC_DEFAULT_MODEL "
        "AnthropicLLMClient anthropic_cache_params"
    ).split()
    for sym in anthropic_syms:
        assert getattr(legacy_anthropic, sym) is getattr(llm_pkg, sym)

    replay_syms = (
        "DEFAULT_REPLAY_DIR ReplayStore compute_replay_key sanitize_replay_payload"
    ).split()
    for sym in replay_syms:
        assert getattr(legacy_replay, sym) is getattr(llm_pkg, sym)


def test_refactored_retry_after_and_openai_parsers_direct() -> None:
    """Direct sanity checks on refactored ``parse_retry_after`` and OpenAI parsers."""
    assert parse_retry_after("2.5", max_delay_seconds=2.0) == 2.0
    assert parse_retry_after(True) is None
    assert parse_retry_after("-3") is None

    calls = _parse_openai_tool_calls(
        [{"id": "tc_1", "function": {"name": "bi_query", "arguments": '{"k": 1}'}}]
    )
    assert len(calls) == 1 and calls[0].name == "bi_query" and calls[0].arguments == {"k": 1}

    resp = _parse_openai_response(
        {
            "model": "gpt-4o-mini",
            "choices": [{"message": {"content": [{"text": "ok"}], "parsed": {"a": 1}}}],
            "usage": {"input_tokens": 5, "output_tokens": 2, "cost_usd": "0.001"},
        },
        default_model="fallback",
        schema=None,
        latency_ms=12,
    )
    assert resp.content == "ok" and resp.parsed == {"a": 1}
    assert resp.usage.tokens_in == 5 and resp.usage.tokens_out == 2
