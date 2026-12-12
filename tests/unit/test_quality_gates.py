"""Unit and anti-bypass tests for tools/quality_gates.py (temp git repos + real-repo smoke)."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools import quality_gates as qg

ROOT = Path(__file__).resolve().parents[2]
GATES = ROOT / "tools" / "quality_gates.py"
V2_COMMIT = "f6bdf8f"
V21_COMMIT = "3721d17"  # v2.1.0 = main before v3; CI judges --base-ref main
PYPROJECT = """[tool.ruff]
line-length = 100

[tool.ruff.lint.mccabe]
max-complexity = 12

[tool.quality-gates]
commit_exclude = ["tests/golden/**", "quality_baseline.json"]
"""


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    cmd = ["git", "-c", "commit.gpgsign=false", *args]
    return subprocess.run(
        cmd, cwd=repo, capture_output=True, text=True, encoding="utf-8", check=True
    )


def gate(repo: Path, *args: str, env: dict[str, str] | None = None):
    environ = {k: v for k, v in os.environ.items() if k != "ALLOW_LARGE_COMMIT"}
    environ.update(env or {})
    return subprocess.run(
        [sys.executable, str(GATES), *args],
        cwd=repo,
        env=environ,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def put(repo: Path, rel: str, text: str) -> None:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(text.encode("utf-8"))


def commit(repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return head(repo)


def head(repo: Path) -> str:
    return git(repo, "rev-parse", "HEAD").stdout.strip()


def baseline(repo: Path) -> dict[str, int]:
    return json.loads((repo / "quality_baseline.json").read_text(encoding="utf-8"))


def write_baseline(repo: Path, data: dict[str, int]) -> None:
    put(repo, "quality_baseline.json", json.dumps(data, indent=1, sort_keys=True) + "\n")


def numbered(count: int) -> str:
    return "".join(f"value_{i} = {i}\n" for i in range(count))


def make_func(name: str, size: int, salt: int, indent: str = "", args: str = "argument") -> str:
    """A function of exactly `size` lines, one statement, unique text per `salt`."""
    items = [f"{indent}        ({i}, {salt}, 'item')," for i in range(size - 3)]
    head_lines = [f"{indent}def {name}({args}):", f"{indent}    return ["]
    return "\n".join([*head_lines, *items, f"{indent}    ]"]) + "\n"


def make_branchy(name: str, ifs: int, salt: int, indent: str = "", args: str = "x") -> str:
    """Cyclomatic complexity `ifs + 1`, `ifs` returns and `ifs` branches."""
    lines = [f"{indent}def {name}({args}):"]
    for i in range(ifs):
        lines += [f"{indent}    if x == {i}:", f"{indent}        return {i + salt}"]
    return "\n".join(lines) + "\n"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "gates@example.com")
    git(tmp_path, "config", "user.name", "Gates Test")
    git(tmp_path, "config", "core.autocrlf", "false")
    put(tmp_path, "pyproject.toml", PYPROJECT)
    commit(tmp_path, "init")
    return tmp_path


def has_commit(ref: str) -> bool:
    probe = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


# 1. Qualified symbol keys ----------------------------------------------------------------------


def test_iter_defs_qualifies_methods_and_nested_functions() -> None:
    src = (
        "class A:\n    def run(self):\n        def inner():\n            pass\n\n"
        "class B:\n    def run(self):\n        pass\n\ndef outer():\n    pass\n"
    )
    names = [qual for qual, _, _ in qg.iter_defs(ast.parse(src))]
    assert names == ["A.run", "A.run.inner", "B.run", "outer"]


def test_same_method_name_in_two_classes_is_recorded_separately(repo: Path) -> None:
    methods = [("ClassA", 85, 1), ("ClassB", 90, 2)]
    parts = [
        f"class {cls}:\n" + make_func("run", size, salt, "    ", "self, argument")
        for cls, size, salt in methods
    ]
    put(repo, "mod.py", "\n\n".join(parts))
    assert gate(repo, "check", "--write-baseline").returncode == 0
    saved = baseline(repo)
    assert saved["func:mod.py:ClassA.run"] == 85
    assert saved["func:mod.py:ClassB.run"] == 90


def test_nested_function_gets_its_own_qualified_key(repo: Path) -> None:
    inner = make_func("inner", 82, 3, "    ")
    put(repo, "mod.py", f"def outer():\n{inner}    return inner\n")
    assert gate(repo, "check", "--write-baseline").returncode == 0
    saved = baseline(repo)
    assert saved["func:mod.py:outer.inner"] == 82
    assert saved["func:mod.py:outer"] == 84


def test_overloads_and_conditional_redefinitions_keep_the_longest(repo: Path) -> None:
    stubs = (
        "@overload\ndef f(x: int) -> int:\n    ...\n\n\n@overload\ndef f(x: str) -> str:\n    ...\n"
    )
    overloaded = f"from typing import overload\n\n\n{stubs}\n\n{make_func('f', 84, 4, args='x')}"
    branches = (
        'if __name__ == "__main__":\n'
        + make_func("g", 86, 5, "    ")
        + "else:\n"
        + make_func("g", 82, 6, "    ")
    )
    put(repo, "mod.py", overloaded + "\n\n" + branches)
    assert gate(repo, "check", "--write-baseline").returncode == 0
    saved = baseline(repo)
    assert saved["func:mod.py:f"] == 84
    assert saved["func:mod.py:g"] == 86


# 2. Ruff complexity ratchet + --ignore-noqa ----------------------------------------------------


def test_ruff_rules_are_ratcheted_per_symbol_rule_and_metric(repo: Path) -> None:
    def source(ifs: int) -> str:
        method = make_branchy("method", 13, 200, "    ", "self, x")
        return make_branchy("branchy", ifs, 100) + "\n\nclass Box:\n" + method

    put(repo, "mod.py", source(13))
    assert gate(repo, "check", "--write-baseline").returncode == 0
    saved = baseline(repo)
    assert saved["ruff:mod.py:branchy:C901"] == 14
    assert saved["ruff:mod.py:branchy:PLR0911"] == 13
    assert saved["ruff:mod.py:branchy:PLR0912"] == 13
    assert saved["ruff:mod.py:Box.method:C901"] == 14
    commit(repo, "baseline")
    assert gate(repo, "check").returncode == 0
    put(repo, "mod.py", source(14))
    grown = gate(repo, "check")
    assert grown.returncode == 1
    assert "branchy" in grown.stdout and "grew past baseline" in grown.stdout
    put(repo, "mod.py", source(12))
    assert gate(repo, "check").returncode == 0


def test_ruff_rules_skip_files_matching_ruff_exclude(repo: Path) -> None:
    put(repo, "tests/test_big.py", make_branchy("test_branchy", 13, 1))
    assert gate(repo, "check", "--write-baseline").returncode == 0
    assert baseline(repo) == {}


@pytest.mark.parametrize("pragma", ["# noqa: F401", "# noqa"])
def test_noqa_cannot_hide_strict_findings_or_enter_the_baseline(repo: Path, pragma: str) -> None:
    put(repo, "mod.py", f"import os  {pragma}\n")
    written = gate(repo, "check", "--write-baseline")
    assert written.returncode == 1
    assert "F401" in written.stdout
    assert not (repo / "quality_baseline.json").exists()
    checked = gate(repo, "check")
    assert checked.returncode == 1
    assert "mod.py:1 F401" in checked.stdout


def test_noqa_cannot_hide_a_new_complexity_violation(repo: Path) -> None:
    assert gate(repo, "check", "--write-baseline").returncode == 0
    commit(repo, "empty baseline")
    hidden = make_branchy("branchy", 13, 1).replace("(x):", "(x):  # noqa: C901, PLR0911, PLR0912")
    put(repo, "mod.py", hidden)
    result = gate(repo, "check")
    assert result.returncode == 1
    assert "C901" in result.stdout


# 3. New files get zero debt --------------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [lambda: make_func("big", 88, 7), lambda: make_branchy("big", 13, 7)],
    ids=["unsplit-long-function", "unsplit-complex-function"],
)
def test_moving_a_symbol_into_a_new_file_gets_no_baseline_slot(repo: Path, make) -> None:
    keep = "def keep(x):\n    return x + 1\n"
    put(repo, "old.py", make() + "\n\n" + keep)
    assert gate(repo, "check", "--write-baseline").returncode == 0
    commit(repo, "baseline")
    assert gate(repo, "check").returncode == 0
    put(repo, "old.py", keep)
    put(repo, "new.py", make())
    moved = gate(repo, "check")
    assert moved.returncode == 1
    assert "new.py" in moved.stdout


def test_new_oversized_file_fails_while_old_debt_stays_allowed(repo: Path) -> None:
    put(repo, "old.py", numbered(520))
    assert gate(repo, "check", "--write-baseline").returncode == 0
    commit(repo, "baseline")
    assert gate(repo, "check").returncode == 0
    put(repo, "other.py", numbered(501))
    result = gate(repo, "check")
    assert result.returncode == 1
    assert "other.py: 501 lines" in result.stdout
    put(repo, "other.py", numbered(500))
    put(repo, "old.py", numbered(521))
    assert gate(repo, "check").returncode == 1


# 4. staged with -M -----------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["ls-files", "diff", "rev-list", "diff-tree"])
def test_git_failures_close_gates(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run_git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
        if args[0] == command:
            return subprocess.CompletedProcess(args, 1, "", "git failed")
        assert args[0] == "rev-list"
        return subprocess.CompletedProcess(args, 0, "abc\n", "")

    monkeypatch.setattr(qg, "run_git", run_git)
    monkeypatch.setattr(qg, "repo_root", lambda: tmp_path)
    monkeypatch.delenv("ALLOW_LARGE_COMMIT", raising=False)
    with pytest.raises(qg.GateError, match="git failed"):
        if command == "ls-files":
            qg.source_files(tmp_path, qg.DEFAULTS)
        elif command == "diff":
            qg.cmd_staged()
        else:
            qg.cmd_commits("HEAD")
    if command == "diff":
        with pytest.raises(qg.GateError, match="git failed"):
            qg.staged_paths(tmp_path)


def test_git_paths_preserve_unicode_and_spaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    paths = ["café.py", "hồ sơ.py"]
    for path in paths:
        put(tmp_path, path, "")

    def run_git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
        assert "-z" in args
        return subprocess.CompletedProcess(args, 0, "\0".join([*paths, ""]), "")

    monkeypatch.setattr(qg, "run_git", run_git)
    assert qg.source_files(tmp_path, qg.DEFAULTS) == paths
    assert qg.staged_paths(tmp_path) == set(paths)


def test_staged_pure_rename_costs_zero_lines(repo: Path) -> None:
    put(repo, "có dấu.py", numbered(400))
    commit(repo, "add")
    git(repo, "mv", "có dấu.py", "tên mới.py")
    assert gate(repo, "staged").returncode == 0
    raw = git(repo, "diff", "--cached", "-M", "--numstat", "-z").stdout
    assert qg.diff_lines(raw, qg.load_config(repo)) == 0


def test_staged_rename_with_edits_counts_only_the_edit(repo: Path) -> None:
    put(repo, "src.py", numbered(600))
    commit(repo, "add")
    git(repo, "mv", "src.py", "dst.py")
    put(repo, "dst.py", numbered(600).replace("value_5 =", "other_5 =", 1))
    git(repo, "add", "-A")
    raw = git(repo, "diff", "--cached", "-M", "--numstat", "-z").stdout
    assert qg.diff_lines(raw, qg.load_config(repo)) == 2
    assert gate(repo, "staged").returncode == 0


def test_staged_blocks_large_edits_but_not_golden_files(repo: Path) -> None:
    put(repo, "big.py", numbered(501))
    git(repo, "add", "big.py")
    blocked = gate(repo, "staged")
    assert blocked.returncode == 1
    assert "BLOCKED" in blocked.stderr
    assert gate(repo, "staged", env={"ALLOW_LARGE_COMMIT": "1"}).returncode == 0
    git(repo, "reset", "-q")
    put(repo, "tests/golden/huge.json", numbered(2000))
    git(repo, "add", "tests/golden/huge.json")
    assert gate(repo, "staged").returncode == 0


# 5. commits <rev-range> ------------------------------------------------------------------------


def test_commits_catches_a_large_commit_even_with_allow_flag(repo: Path) -> None:
    start = head(repo)
    put(repo, "small.py", numbered(10))
    small = commit(repo, "small")
    put(repo, "big.py", numbered(600))
    big = commit(repo, "big")
    put(repo, "tests/golden/huge.json", numbered(2000))
    commit(repo, "golden")
    flagged = gate(repo, "commits", f"{start}..HEAD", env={"ALLOW_LARGE_COMMIT": "1"})
    assert flagged.returncode == 1
    assert flagged.stdout.count("FAIL commit") == 1
    assert big[:10] in flagged.stdout
    assert gate(repo, "commits", f"{start}..{small}").returncode == 0


def test_commits_includes_the_root_commit_and_fails_on_a_bad_range(repo: Path) -> None:
    root = head(repo)
    root_only = gate(repo, "commits", root)
    assert root_only.returncode == 0
    assert "1 commits" in root_only.stdout
    bad = gate(repo, "commits", "no-such-ref..HEAD")
    assert bad.returncode == 1
    assert "cannot list commits" in bad.stderr


@pytest.mark.skipif(not has_commit(V2_COMMIT), reason="v2.0.0 commit is not available")
def test_real_repo_commits_since_v2_stay_within_the_limit() -> None:
    result = gate(ROOT, "commits", f"{V2_COMMIT}..HEAD")
    assert result.returncode == 0, result.stdout


# 6. --base-ref anti-tampering ------------------------------------------------------------------


def seeded(repo: Path) -> str:
    """Commit code with debt, then the baseline; return the commit before the baseline."""
    put(repo, "a.py", make_func("big", 85, 1) + "\n\ndef keep(x):\n    return x\n")
    before = commit(repo, "code")
    assert gate(repo, "check", "--write-baseline").returncode == 0
    commit(repo, "baseline")
    return before


def test_base_ref_bootstraps_from_the_commit_that_first_added_the_baseline(repo: Path) -> None:
    before = seeded(repo)
    ok = gate(repo, "check", "--base-ref", before)
    assert ok.returncode == 0, ok.stdout
    assert gate(repo, "check", "--base-ref", "HEAD").returncode == 0


def test_base_ref_rejects_an_added_key_even_when_the_code_is_clean(repo: Path) -> None:
    before = seeded(repo)
    write_baseline(repo, {**baseline(repo), "func:ghost.py:phantom": 99})
    tampered = gate(repo, "check", "--base-ref", before)
    assert tampered.returncode == 1
    assert "FAIL baseline-tamper: func:ghost.py:phantom" in tampered.stdout


def test_base_ref_rejects_a_raised_value_and_code_that_grew(repo: Path) -> None:
    before = seeded(repo)
    write_baseline(repo, {**baseline(repo), "func:a.py:big": 200})
    raised = gate(repo, "check", "--base-ref", before)
    assert raised.returncode == 1
    assert "baseline-tamper: func:a.py:big" in raised.stdout
    put(repo, "a.py", make_func("big", 90, 1))
    write_baseline(repo, {"func:a.py:big": 90})
    grown = gate(repo, "check", "--base-ref", before)
    assert grown.returncode == 1
    assert "grew past baseline" in grown.stdout


def test_base_ref_allows_ratcheting_down_and_removing_fixed_keys(repo: Path) -> None:
    before = seeded(repo)
    put(repo, "a.py", make_func("big", 82, 1))
    assert gate(repo, "check", "--write-baseline").returncode == 0
    assert baseline(repo) == {"func:a.py:big": 82}
    assert gate(repo, "check", "--base-ref", before).returncode == 0
    put(repo, "a.py", make_func("big", 10, 1))
    assert gate(repo, "check", "--write-baseline").returncode == 0
    assert baseline(repo) == {}
    assert gate(repo, "check", "--base-ref", before).returncode == 0


def test_base_ref_fails_loudly_on_invalid_ref_or_missing_baseline(repo: Path) -> None:
    invalid = gate(repo, "check", "--base-ref", "no-such-ref")
    assert invalid.returncode == 1
    assert "not a commit" in invalid.stderr
    missing = gate(repo, "check", "--base-ref", "HEAD")
    assert missing.returncode == 1
    assert "exists neither" in missing.stderr


@pytest.mark.skipif(not has_commit(V21_COMMIT), reason="v2.1.0 commit is not available")
def test_real_repo_passes_against_the_v21_baseline() -> None:
    result = gate(ROOT, "check", "--base-ref", V21_COMMIT)
    assert result.returncode == 0, result.stdout
