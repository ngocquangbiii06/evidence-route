"""AST, DAG, PEP 420, CLI, monkeypatch seam, and budget tests for eval.{metrics,runner,stats}."""

from __future__ import annotations

import ast
import graphlib
import subprocess
import sys
from pathlib import Path

from eval import metrics as metrics_pkg
from eval import runner as runner_pkg
from tools import quality_gates

REPO_ROOT = Path(__file__).resolve().parents[2]
STATS_PATH = REPO_ROOT / "eval" / "stats.py"
METRICS_DIR = REPO_ROOT / "eval" / "metrics"
RUNNER_DIR = REPO_ROOT / "eval" / "runner"

METRICS_DAG: dict[str, set[str]] = {
    "models": set(),
    "validate": {"models"},
    "summarize": {"models"},
    "compare": {"models", "validate", "summarize"},
    "__init__": {"models", "compare"},
}
METRICS_EXTERNALS = frozenset({"eval.datasets.schema", "eval.grade", "eval.stats"})
METRICS_FORBIDDEN = ("eval.runner", "eval.report", "eval.taxonomy", "eval.v1_bridge")

RUNNER_DAG: dict[str, set[str]] = {
    "config": set(),
    "manifest": {"config"},
    "isolation": {"config"},
    "replicates": {"config", "isolation"},
    "execute": {"config", "manifest", "isolation", "replicates"},
    "cli": {"config", "execute"},
    "__main__": {"cli"},
    "__init__": {"config", "manifest", "isolation", "execute", "cli"},
}
RUNNER_EXTERNALS = frozenset(
    {
        "eval.common.telemetry",
        "eval.datasets.schema",
        "eval.grade",
        "eval.metrics",
        "eval.report",
        "eval.v1_bridge",
    }
)
RUNNER_FORBIDDEN = ("eval.taxonomy", "eval._runner_parts")

REQUIRED_METRICS_EXPORTS = (
    "BenchmarkMetrics CaseExecutionRecord ClusterHypothesisComparison FamilySummary "
    "PairedComparison SystemMetrics SystemSummary VariantName compute_benchmark_metrics"
).split()
REQUIRED_RUNNER_EXPORTS = (
    "DEFAULT_BOOTSTRAP_RESAMPLES DEFAULT_DATASET_PATH DEFAULT_RECEIPTS_DIR DEFAULT_SEED "
    "DEFAULT_V2_VARIANTS DEFAULT_VARIANTS REGISTERED_TEST_V2_MODEL EvalMode EvalRunBundle "
    "EvalRunnerConfig VariantRunnerFactory VariantRunnerProtocol build_locked_llm_client "
    "compute_file_sha256 is_locked_test_path main parse_args parse_variants run_evaluation "
    "run_evaluation_sync verify_manifest_sha256 _CaseIsolatedReplayStore _CountingLLMClient "
    "_validate_injected_llm_client_for_locked_test _require_isolated_replay_dir "
    "_require_locked_live_replay_policy _format_cli_summary _build_shared_mcp_pool"
).split()


def _extract_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"Relative import disallowed in {path.name}."
            if node.module:
                found.append(node.module)
        elif isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
    return found


def _assert_package_dag(
    pkg_dir: Path,
    pkg_prefix: str,
    allowed_edges: dict[str, set[str]],
    allowed_externals: frozenset[str],
    forbidden_prefixes: tuple[str, ...],
) -> None:
    py_files = sorted(pkg_dir.glob("*.py"))
    assert {p.stem for p in py_files} == set(allowed_edges)

    graph: dict[str, set[str]] = {}
    for path in py_files:
        mod, edges = path.stem, set()
        for target in _extract_imports(path):
            assert not any(
                target == pfx or target.startswith(f"{pfx}.") for pfx in forbidden_prefixes
            ), f"{pkg_prefix}/{path.name} imports forbidden module {target!r}"
            if target.startswith(f"{pkg_prefix}."):
                sub = target.removeprefix(f"{pkg_prefix}.").split(".")[0]
                if sub != mod:
                    edges.add(sub)
            elif target == pkg_prefix:
                raise AssertionError(f"{path.name} must not import top-level {pkg_prefix}.")
            elif target.startswith("eval."):
                assert target in allowed_externals, f"{path.name} imports disallowed {target!r}"
        assert not (edges - allowed_edges[mod]), f"{path.name} disallowed edges: {edges}"
        graph[mod] = edges

    list(graphlib.TopologicalSorter(graph).static_order())


def test_eval_metrics_and_runner_internal_dags_are_acyclic() -> None:
    """Internal ``eval.metrics`` and ``eval.runner`` graphs obey strict acyclic layered DAGs."""
    _assert_package_dag(
        METRICS_DIR, "eval.metrics", METRICS_DAG, METRICS_EXTERNALS, METRICS_FORBIDDEN
    )
    _assert_package_dag(RUNNER_DIR, "eval.runner", RUNNER_DAG, RUNNER_EXTERNALS, RUNNER_FORBIDDEN)


def test_pep420_layout_size_budgets_and_zero_gate_violations() -> None:
    """PEP 420 invariant, file/combined budgets (<=3420L), and zero gate debt hold."""
    assert not (REPO_ROOT / "eval" / "__init__.py").exists()
    assert not (REPO_ROOT / "eval" / "metrics.py").exists()
    assert not (REPO_ROOT / "eval" / "runner.py").exists()
    assert STATS_PATH.is_file()

    stats_lines = len(STATS_PATH.read_text(encoding="utf-8").splitlines())
    assert stats_lines <= 480, f"eval/stats.py exceeds 480 lines ({stats_lines}L)"

    pkg_files = [*sorted(METRICS_DIR.glob("*.py")), *sorted(RUNNER_DIR.glob("*.py"))]
    total_lines = stats_lines + sum(
        len(p.read_text(encoding="utf-8").splitlines()) for p in pkg_files
    )
    for path in pkg_files:
        assert len(path.read_text(encoding="utf-8").splitlines()) <= 450, path.name
    assert total_lines <= 3420, f"Combined stats+metrics+runner is {total_lines}L (> 3420L)"

    cfg = quality_gates.load_config(REPO_ROOT)
    report, _ = quality_gates.collect(REPO_ROOT, cfg)
    owned = {p.relative_to(REPO_ROOT).as_posix() for p in [STATS_PATH, *pkg_files]}
    assert not [k for k, paths in report.paths.items() if paths & owned]
    assert not [msg for path, msg in report.strict if path in owned]


def test_exports_os_scandir_seam_and_runner_cli_entrypoint() -> None:
    """Exports, ``os.scandir`` monkeypatch seam, and ``python -m eval.runner --help`` hold."""
    for name in REQUIRED_METRICS_EXPORTS:
        assert hasattr(metrics_pkg, name), f"Missing export {name!r} on eval.metrics"
    for name in REQUIRED_RUNNER_EXPORTS:
        assert hasattr(runner_pkg, name), f"Missing export {name!r} on eval.runner"

    iso_nodes = list(ast.walk(ast.parse((RUNNER_DIR / "isolation.py").read_text(encoding="utf-8"))))
    assert any(
        isinstance(n, ast.Import) and any(a.name == "os" for a in n.names) for n in iso_nodes
    )
    assert not any(
        isinstance(n, ast.ImportFrom)
        and n.module == "os"
        and any(a.name == "scandir" for a in n.names)
        for n in iso_nodes
    )
    assert any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "os"
        and n.func.attr == "scandir"
        for n in iso_nodes
    )

    proc = subprocess.run(
        [sys.executable, "-m", "eval.runner", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (
        "--dataset" in proc.stdout and "--variants" in proc.stdout and "--replay-dir" in proc.stdout
    )
