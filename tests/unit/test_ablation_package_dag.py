"""The ``evidence_route.ablation`` package stays a tiny leaf: stdlib + pydantic + contracts only."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ABLATION_DIR = Path(__file__).resolve().parents[2] / "src" / "evidence_route" / "ablation"
ALLOWED_PREFIXES = ("pydantic", "evidence_route.contracts", "evidence_route.ablation")
MAX_PACKAGE_LINES = 180


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name}: relative imports are not allowed"
            found.append(node.module or "")
    return found


def _is_allowed(module: str) -> bool:
    if module == "__future__" or module.split(".")[0] in sys.stdlib_module_names:
        return True
    return any(module == p or module.startswith(f"{p}.") for p in ALLOWED_PREFIXES)


def test_ablation_package_imports_only_stdlib_pydantic_and_contracts() -> None:
    files = sorted(ABLATION_DIR.glob("*.py"))
    assert {p.name for p in files} == {"__init__.py", "profile.py"}
    for path in files:
        bad = [m for m in _imports(path) if not _is_allowed(m)]
        assert not bad, f"{path.name} imports disallowed modules: {bad}"


def test_ablation_package_line_budget() -> None:
    total = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in ABLATION_DIR.glob("*.py"))
    assert total <= MAX_PACKAGE_LINES, f"ablation package is {total} lines (> {MAX_PACKAGE_LINES})"
