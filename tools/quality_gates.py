"""Mechanical quality gates for agent-written repos (stdlib + ruff, Python >= 3.12).

Commands:
  python tools/quality_gates.py check                   # sizes, duplicated blocks, ruff complexity
  python tools/quality_gates.py check --write-baseline  # record today's debt (legacy repos)
  python tools/quality_gates.py check --only-staged     # pre-commit: only files being committed
  python tools/quality_gates.py check --base-ref <ref>  # CI: judge against <ref>'s baseline
  python tools/quality_gates.py staged                  # size of the staged diff (-M renames = 0)
  python tools/quality_gates.py commits <rev-range>     # CI: every commit <= max_commit_lines

Limits come from `[tool.quality-gates]` in pyproject.toml (all optional):
  max_file_lines = 500, max_function_lines = 80, dup_window = 8, max_commit_lines = 500,
  exclude, dup_exclude, ruff_exclude, commit_exclude = [...], ruff_rules = [...],
  baseline = "quality_baseline.json"

Baseline keys: file:<path>, func:<path>:<qualname>, dup:<digest>, ruff:<path>:<qualname>:<code>,
plus the v3 anti-patching keys of tools/v3_gates.py (leak, regex/matcher ratchet, grader).
It is a ratchet: an old violation may stay but must not grow; any new key fails (new files and
new symbols get zero debt). `--base-ref` reads the baseline from <ref> (or from the commit that
first added it) and rejects a working-tree baseline that adds keys or raises values, except
v3 keys today's gates also report on <ref> itself (see `legacy_allowance`).
`ruff --ignore-noqa` findings outside `ruff_rules` always fail and never enter the baseline.
Escape hatches for a human: ALLOW_LARGE_COMMIT=1 (staged only), SKIP_QUALITY_GATES=1 (hook only).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import fnmatch
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

if __package__:
    from . import v3_gates
else:
    import v3_gates

SOURCE_EXTS = {".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}
STRICT_RULES = ["E", "F", "I", "B", "UP", "W"]
METRIC = re.compile(r"(\d+)\s*>\s*\d+")
DEFAULTS = {
    "max_file_lines": 500,
    "max_function_lines": 80,
    "dup_window": 8,
    "max_commit_lines": 500,
    "baseline": "quality_baseline.json",
    "exclude": "**/node_modules/** **/.venv/** **/dist/** **/build/** **/.next/** "
    "**/migrations/** **/*.min.js **/vendor/** **/generated/**".split(),
    "dup_exclude": ["tests/**", "**/tests/**", "**/test_*.py", "**/*.test.*", "**/*.spec.*"],
    "ruff_rules": ["C901", "PLR0911", "PLR0912", "PLR0915"],
    "ruff_exclude": ["tests/**", "**/tests/**", "**/test_*.py"],
    "commit_exclude": "*.lock **/*.lock package-lock.json pnpm-lock.yaml yarn.lock **/*.csv "
    "**/*.jsonl **/*.svg **/*.snap quality_baseline.json".split(),
}


class GateError(Exception):
    """A gate could not run (bad ref, missing baseline, ruff failure); reported as exit 1."""


@dataclass
class Report:
    violations: dict[str, int] = field(default_factory=dict)
    details: dict[str, str] = field(default_factory=dict)
    paths: dict[str, set[str]] = field(default_factory=dict)
    defs: dict[str, list[tuple[str, int, int]]] = field(default_factory=dict)
    strict: list[tuple[str, str]] = field(default_factory=list)
    trees: dict[str, ast.Module] = field(default_factory=dict)

    def add(self, key: str, value: int, detail: str, paths: set[str]) -> None:
        if value > self.violations.get(key, 0):  # same key twice (@overload): keep the larger
            self.violations[key] = value
            self.details[key] = detail
            self.paths[key] = paths


def run_git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", check=False
    )


def repo_root() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False
    )
    return Path(out.stdout.strip()) if out.returncode == 0 else Path.cwd()


def load_config(root: Path) -> dict:
    cfg = dict(DEFAULTS)
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        cfg.update(data.get("tool", {}).get("quality-gates", {}))
    return cfg


def matches(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, pat) for pat in patterns)


def git_output(root: Path, command: str, *args: str) -> str:
    out = run_git(root, command, *args)
    if out.returncode != 0:
        raise GateError(f"git {command} failed: {out.stderr.strip()}")
    return out.stdout


def git_paths(root: Path, command: str, *args: str) -> set[str]:
    return {p for p in git_output(root, command, *args, "-z").split("\0") if p}


def source_files(root: Path, cfg: dict) -> list[str]:
    paths = git_paths(root, "ls-files", "-co", "--exclude-standard")
    return sorted(
        p
        for p in paths
        if Path(p).suffix in SOURCE_EXTS and not matches(p, cfg["exclude"]) and (root / p).is_file()
    )


def iter_defs(node: ast.AST, scope: str = "") -> Iterator[tuple[str, int, int]]:
    """Yield (qualname, first line, last line) of every function: `Cls.method`, `outer.inner`."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.expr):
            continue
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            qual = f"{scope}.{child.name}" if scope else child.name
            if not isinstance(child, ast.ClassDef):
                yield qual, child.lineno, child.end_lineno or child.lineno
            yield from iter_defs(child, qual)
        else:
            yield from iter_defs(child, scope)


def check_file_and_functions(root: Path, path: str, cfg: dict, report: Report) -> list[str]:
    text = (root / path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    if len(lines) > cfg["max_file_lines"]:
        report.add(f"file:{path}", len(lines), f"{path}: {len(lines)} lines", {path})
    if path.endswith(".py"):
        try:
            report.trees[path] = ast.parse(text)
            report.defs[path] = list(iter_defs(report.trees[path]))
        except SyntaxError:
            return lines
        for qual, start, end in report.defs[path]:
            size = end - start + 1
            if size > cfg["max_function_lines"]:
                detail = f"{path}:{start} {qual}() {size} lines"
                report.add(f"func:{path}:{qual}", size, detail, {path})
    return lines


def check_duplicates(texts: dict[str, list[str]], cfg: dict, report: Report) -> None:
    window = cfg["dup_window"]
    seen: dict[str, list[tuple[str, int]]] = {}
    for path, lines in texts.items():
        if matches(path, cfg["dup_exclude"]):
            continue
        stripped = [ln.strip() for ln in lines]
        for i in range(len(stripped) - window + 1):
            block = stripped[i : i + window]
            if sum(1 for b in block if len(b) > 12) < window - 1:
                continue
            digest = hashlib.sha1("\n".join(block).encode("utf-8")).hexdigest()[:16]
            seen.setdefault(digest, []).append((path, i + 1))
    for digest, locs in seen.items():
        if len(locs) > 1:
            where = ", ".join(f"{p}:{n}" for p, n in locs[:4])
            detail = f"duplicated {window}-line block at {where}"
            report.add(f"dup:{digest}", len(locs), detail, {p for p, _ in locs})


def owner(defs: list[tuple[str, int, int]], row: int) -> str:
    """Qualified name of the innermost function containing `row`, else `<module>`."""
    inside = [(end - start, qual) for qual, start, end in defs if start <= row <= end]
    return min(inside)[1] if inside else "<module>"


def check_ruff(root: Path, cfg: dict, paths: list[str], report: Report) -> None:
    """Run ruff with `--ignore-noqa`: strict rules must be clean, `ruff_rules` are ratcheted."""
    files = [p for p in paths if p.endswith(".py")]
    if not files:
        return
    select = ",".join(STRICT_RULES + cfg["ruff_rules"])
    cmd = [sys.executable, "-m", "ruff", "check", "--select", select, "--ignore-noqa"]
    cmd += ["--no-cache", "--output-format", "json", "--", *files]
    proc = subprocess.run(
        cmd, cwd=root, capture_output=True, text=True, encoding="utf-8", check=False
    )
    if proc.returncode not in (0, 1):
        raise GateError(f"ruff failed to run: {proc.stderr.strip()}")
    for diag in json.loads(proc.stdout or "[]"):
        path = os.path.relpath(diag["filename"], root).replace(os.sep, "/")
        code, row, message = str(diag["code"]), diag["location"]["row"], diag["message"]
        if code not in cfg["ruff_rules"]:
            report.strict.append((path, f"{path}:{row} {code} {message} (ruff --ignore-noqa)"))
        elif not matches(path, cfg["ruff_exclude"]):
            found = METRIC.search(message)
            qual = owner(report.defs.get(path, []), row)
            detail = f"{path}:{row} {qual}() {code} {message}"
            report.add(f"ruff:{path}:{qual}:{code}", int(found[1]) if found else 0, detail, {path})


def collect(root: Path, cfg: dict) -> tuple[Report, int]:
    """All gates; GC paused so the ASTs kept for v3_gates are not rescanned (~0.5 s)."""
    report, was_enabled = Report(), gc.isenabled()
    gc.disable()
    try:
        paths = source_files(root, cfg)
        texts = {p: check_file_and_functions(root, p, cfg, report) for p in paths}
        check_duplicates(texts, cfg, report)
        v3_gates.check(root, report.trees, report.add)
        if v3_gates.leak_index_stale(root):
            stale = f"leak-index-stale: {v3_gates.LEAK_INDEX} differs from build_leak_index.py"
            report.strict.append((v3_gates.LEAK_INDEX, stale))
        check_ruff(root, cfg, paths, report)
    finally:
        if was_enabled:
            gc.enable()
    return report, len(paths)


def load_baseline(root: Path, cfg: dict) -> dict[str, int]:
    path = root / cfg["baseline"]
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def exceeds(values: dict[str, int], limits: dict[str, int]) -> list[str]:
    """Keys that are absent from `limits` or above their limit."""
    return sorted(k for k, v in values.items() if k not in limits or v > limits[k])


def anchor_baseline(root: Path, cfg: dict, ref: str) -> dict[str, int]:
    """Baseline of `ref`; if `ref` has none yet, the one in the first commit that added it."""
    if run_git(root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode != 0:
        raise GateError(f"--base-ref {ref!r} is not a commit in this repository")
    name = cfg["baseline"]
    blob = run_git(root, "show", f"{ref}:{name}")
    if blob.returncode != 0:
        added = run_git(
            root, "log", "--reverse", "--diff-filter=A", "--format=%H", f"{ref}..HEAD", "--", name
        )
        if not added.stdout.split():
            raise GateError(f"{name} exists neither in {ref!r} nor in any commit of {ref}..HEAD")
        blob = run_git(root, "show", f"{added.stdout.split()[0]}:{name}")
    anchor = json.loads(blob.stdout)
    if not v3_gates.v3_subset(anchor):  # `ref` predates the v3 gates: first commit that has them
        sha = v3_anchor_commit(root, cfg, ref)  # (none yet: the working-tree baseline)
        v3 = json.loads(run_git(root, "show", f"{sha}:{name}").stdout) if sha else None
        anchor.update(v3_gates.v3_subset(v3 if v3 is not None else load_baseline(root, cfg)))
    return anchor


def v3_anchor_commit(root: Path, cfg: dict, ref: str) -> str | None:
    """Commit whose baseline first holds v3 keys: `ref` itself, else the first one after it."""
    name = cfg["baseline"]
    log = run_git(root, "log", "--reverse", "--format=%H", f"{ref}..HEAD", "--", name)
    for sha in [ref, *log.stdout.split()]:
        blob = run_git(root, "show", f"{sha}:{name}")
        if blob.returncode == 0 and v3_gates.v3_subset(json.loads(blob.stdout)):
            return sha
    return None


def ref_v3_values(root: Path, ref: str) -> dict[str, int]:
    """v3 keys today's gates report on `ref`'s src/, eval/ and configs/ (current leak index)."""
    top = set(run_git(root, "ls-tree", "--name-only", ref).stdout.split())
    spec = [d for d in ("src", "eval", "configs") if d in top]
    if not spec:
        return {}
    spec += [":(exclude)eval/private", ":(exclude)tmp"]
    with tempfile.TemporaryDirectory() as tmp:
        snap, tar = Path(tmp), Path(tmp) / "ref.tar"
        out = run_git(root, "archive", f"--output={tar}", ref, "--", *spec)
        if out.returncode != 0:
            raise GateError(f"cannot read {ref!r}: {out.stderr.strip()}")
        with tarfile.open(tar) as tf:
            tf.extractall(snap, filter="data")
        for rel in (v3_gates.LEAK_INDEX, v3_gates.LEGAL_CHUNKS):
            if (root / rel).is_file():
                (snap / rel).parent.mkdir(parents=True, exist_ok=True)
                (snap / rel).write_bytes((root / rel).read_bytes())
        trees = {}
        for rel in (p.relative_to(snap).as_posix() for p in snap.rglob("*.py")):
            with contextlib.suppress(SyntaxError):
                trees[rel] = ast.parse((snap / rel).read_text(encoding="utf-8", errors="replace"))
        report = Report()
        v3_gates.check(snap, trees, report.add)
    return report.violations


def legacy_allowance(root: Path, cfg: dict, ref: str, anchor: dict[str, int]) -> dict[str, int]:
    """v3 keys raised over `anchor` up to today's value on `ref`; new `leak:` hashes post-`sha`."""
    current = v3_gates.v3_subset(load_baseline(root, cfg))
    wanted = {k: v for k, v in current.items() if v > anchor.get(k, 0)}
    sha = v3_anchor_commit(root, cfg, ref)
    if not wanted or sha is None:
        return {}
    blob = run_git(root, "show", f"{sha}:{v3_gates.LEAK_INDEX}")
    old_index = set(json.loads(blob.stdout)["hashes"]) if blob.returncode == 0 else set()
    at_ref = ref_v3_values(root, ref)
    return {
        key: max(anchor.get(key, 0), min(value, at_ref[key]))
        for key, value in wanted.items()
        if key in at_ref
        and not (key.startswith("leak:") and key not in anchor and key[-16:] in old_index)
    }


def staged_paths(root: Path) -> set[str]:
    return git_paths(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR")


def finish(report: Report, baseline: dict, found: tuple[list, list, list], nfiles: int) -> int:
    new, strict, tampered = found
    for _, text in strict:
        print(f"FAIL {text}")
    for key in new:
        grew = " (grew past baseline)" if key in baseline else ""
        print(f"FAIL {report.details[key]}{grew}")
    for key in tampered:
        print(f"FAIL baseline-tamper: {key} was added or raised in the working-tree baseline")
    fixed = [k for k in baseline if k not in report.violations]
    if fixed:
        print(f"quality-gates: {len(fixed)} baseline entries are fixed; run with --write-baseline")
    count = len(new) + len(strict) + len(tampered)
    known = len(report.violations) - len(new)
    print(f"quality-gates: {nfiles} files, {count} new violations, {known} in baseline")
    return 1 if count else 0


def cmd_check(args: argparse.Namespace) -> int:
    root = repo_root()
    cfg = load_config(root)
    anchor = anchor_baseline(root, cfg, args.base_ref) if args.base_ref else None
    if anchor is not None:
        anchor.update(legacy_allowance(root, cfg, args.base_ref, anchor))
    report, nfiles = collect(root, cfg)
    if args.write_baseline and not report.strict:
        text = json.dumps(report.violations, indent=1, sort_keys=True) + "\n"
        (root / cfg["baseline"]).write_bytes(text.encode("utf-8"))
        print(
            f"quality-gates: wrote {len(report.violations)} baseline entries to {cfg['baseline']}"
        )
        return 0
    baseline = load_baseline(root, cfg) if anchor is None else anchor
    new, strict = exceeds(report.violations, baseline), report.strict
    if args.only_staged:  # pre-commit: judge only what this commit touches
        staged = staged_paths(root)
        new = [k for k in new if report.paths[k] & staged]
        strict = [s for s in strict if s[0] in staged]
    tampered = [] if anchor is None else exceeds(load_baseline(root, cfg), anchor)
    return finish(report, baseline, (new, strict, tampered), nfiles)


def diff_lines(raw: str, cfg: dict) -> int:
    """Added + deleted lines of `git ... --numstat -z` output, minus `commit_exclude` paths."""
    toks, total, i = raw.split("\0"), 0, 0
    while i < len(toks) and toks[i]:
        added, deleted, path = toks[i].split("\t", 2)
        i += 1
        if not path:  # rename/copy record: the next two tokens are the old and new path
            path, i = toks[i + 1], i + 2
        if added != "-" and not matches(path, cfg["commit_exclude"]):
            total += int(added) + int(deleted)
    return total


def cmd_staged() -> int:
    if os.environ.get("ALLOW_LARGE_COMMIT") == "1":
        return 0
    root = repo_root()
    cfg = load_config(root)
    total = diff_lines(git_output(root, "diff", "--cached", "-M", "--numstat", "-z"), cfg)
    if total > cfg["max_commit_lines"]:
        print(
            f"[BLOCKED by quality-gates] staged diff is {total} lines "
            f"(limit {cfg['max_commit_lines']}). Split the commit, or a human sets "
            "ALLOW_LARGE_COMMIT=1.",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_commits(rev_range: str) -> int:
    """Per-commit size gate for CI; ALLOW_LARGE_COMMIT is deliberately ignored here."""
    root = repo_root()
    cfg = load_config(root)
    revs = run_git(root, "rev-list", "--no-merges", rev_range)
    if revs.returncode != 0:
        raise GateError(f"cannot list commits of {rev_range!r}: {revs.stderr.strip()}")
    shas, over = revs.stdout.split(), 0
    for sha in shas:
        tree = git_output(
            root, "diff-tree", "--no-commit-id", "--root", "-r", "-M", "--numstat", "-z", sha
        )
        total = diff_lines(tree, cfg)
        if total > cfg["max_commit_lines"]:
            over += 1
            print(f"FAIL commit {sha[:10]}: {total} diff lines (limit {cfg['max_commit_lines']})")
    print(f"quality-gates: {len(shas)} commits in {rev_range}, {over} over the limit")
    return 1 if over else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quality_gates", description=__doc__)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    sub = parser.add_subparsers(dest="cmd", required=True)
    check = sub.add_parser("check")
    check.add_argument("--write-baseline", action="store_true")
    check.add_argument("--only-staged", action="store_true")
    check.add_argument("--base-ref", metavar="REF")
    sub.add_parser("staged")
    sub.add_parser("commits").add_argument("rev_range")
    return parser


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "staged":
            return cmd_staged()
        if args.cmd == "commits":
            return cmd_commits(args.rev_range)
        return cmd_check(args)
    except GateError as exc:
        print(f"quality-gates: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
