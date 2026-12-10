"""v3 anti-patching gates (stdlib only), run by `quality_gates.py check` on its parsed ASTs.

Ratchet keys: `leak:<path>:<hash16>` (builder-query 6-gram in src/ strings or configs/, hash + line
only), `regex_calls|regex_branches|regex_chars|vi_matcher_literals:<pkg>` (`re` aliases and loop
variables resolved), `grader_coupling:<path>:<hash16>` and `grader_import:<path>:<module>` (also
through eval.* modules). Static strings resolve concatenation, f-strings, `sep.join` and module- or
function-level constants; regex syntax is blanked before tokenising."""

from __future__ import annotations

import ast
import bisect
import functools
import hashlib
import itertools
import json
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

AddFn = Callable[[str, int, str, set[str]], None]
Env = dict[str, str | tuple[str, ...]]
Lines = list[tuple[int, str]]
Strings = dict[str, Lines]
Parsed = dict[str, tuple[list[ast.AST], Env]]

LEAK_INDEX = "eval/datasets/leak_index.json"
LEGAL_CHUNKS = "data/replay/legal_chunks.json"
BUILDER_SETS = tuple(f"eval/datasets/{n}.jsonl" for n in ("dev", "dev_tune", "dev_v3_tune"))
SRC_PREFIX, GRADE_PREFIX, CONFIG_DIR = "src/evidence_route/", "eval/grade/", "configs"
CONFIG_EXTS = (".json", ".yaml", ".yml", ".csv")
NGRAM_WORDS, HASH_HEX, MIN_PHRASE_CHARS, MIN_PHRASE_WORDS = 6, 16, 18, 4
RE_FUNCS = frozenset("compile search match fullmatch sub subn findall finditer split".split())
STR_MATCHERS = frozenset({"find", "rfind", "index", "startswith", "endswith", "count"})
COLLECTION_CALLS = frozenset({"frozenset", "set", "tuple", "list", "sorted"})
# Modules eval/grade may import from the system under test (locked at v3 W0-1).
_ALLOWED = "contracts shared.stdio shared.text_norm shared.tool_registry".split()
GRADER_IMPORT_ALLOWLIST = frozenset(f"evidence_route.{m}" for m in _ALLOWED)
V3_KEY_PREFIXES = tuple(
    f"{k}:" for k in "leak regex_calls regex_branches regex_chars vi_matcher_literals".split()
) + ("grader_coupling:", "grader_import:")

_TOKEN = re.compile(r"[a-z0-9]+")
_WORD = re.compile(r"[^\W\d_]+")
_IDENTIFIER = re.compile(r"[A-Za-z0-9_.:/-]+")
_MARKS = re.compile("[̀-ͯ᪰-᫿᷀-᷿⃐-⃿︠-︯]")
_UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
_DOC_OWNERS = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_STRING_NODES = (ast.Constant, ast.JoinedStr, ast.BinOp, ast.Call)
_MODULE_NAME = re.compile(r"evidence_route(?:\.\w+)+")
_REGEX_NOISE = re.compile(
    r"\(\?(?:[:=!>]|<[=!]|P?<\w+>)|\\[A-Za-z]|\[\^?(?:\\.|[^\]\\])*\]|\{\d*,?\d*\}|[\\()?*+|^$]"
)


def fold(text: str) -> str:
    """Same folding as `evidence_route.shared.text_norm.fold_ascii` (NFC, lower, no marks)."""
    lowered = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    return _MARKS.sub("", unicodedata.normalize("NFD", lowered))


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(fold(text))


@functools.cache
def token_variants(text: str) -> tuple[list[str], ...]:
    """Tokens of `text`, plus the tokens once regex syntax is blanked (`a\\s+b` -> `a b`)."""
    raw, cleaned = tokens(text), tokens(_REGEX_NOISE.sub(" ", text))
    return (raw,) if cleaned == raw else (raw, cleaned)


def ngrams(words: list[str], size: int = NGRAM_WORDS) -> Iterator[str]:
    return (" ".join(words[i : i + size]) for i in range(len(words) - size + 1))


def gram_hash(gram: str) -> str:
    return hashlib.sha256(gram.encode("utf-8")).hexdigest()[:HASH_HEX]


def split_alternatives(pattern: str) -> list[str]:
    """Split on every `|` that is neither escaped nor inside a `[...]` class."""
    parts, start, i, in_class = [], 0, 0, False
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\":
            i += 2
            continue
        if ch in "[]":
            in_class = ch == "["
        elif ch == "|" and not in_class:
            parts.append(pattern[start:i])
            start = i + 1
        i += 1
    return [*parts, pattern[start:]]


def legal_strings(root: Path) -> list[str]:
    def walk(data: object) -> Iterator[str]:
        if isinstance(data, str):
            yield data
        elif isinstance(data, dict | list):
            for value in data.values() if isinstance(data, dict) else data:
                yield from walk(value)

    path = root / LEGAL_CHUNKS
    return list(walk(json.loads(path.read_text(encoding="utf-8")))) if path.is_file() else []


def index_hashes(root: Path) -> tuple[list[str], list[str]]:
    """(sources, hashes) of builder-query minus legal 6-grams; sealed sets are never read."""
    sources = [name for name in BUILDER_SETS if (root / name).is_file()]
    lines = (line for n in sources for line in (root / n).read_text(encoding="utf-8").splitlines())
    grams = {g for line in lines if line.strip() for g in ngrams(tokens(json.loads(line)["query"]))}
    grams -= {gram for text in legal_strings(root) for gram in ngrams(tokens(text))}
    return sources, sorted({gram_hash(gram) for gram in grams})


def load_leak_index(root: Path) -> frozenset[str] | None:
    path = root / LEAK_INDEX
    if not path.is_file():
        return None
    return frozenset(json.loads(path.read_text(encoding="utf-8"))["hashes"])


def leak_index_stale(root: Path) -> bool:
    """A committed index that lacks or adds even one hash versus a fresh build."""
    index = load_leak_index(root)
    return index is not None and index != frozenset(index_hashes(root)[1])


def static_str(node: ast.AST, env: Env) -> str | None:
    """Value of a string expression known without running code, else None."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        return "".join(static_str(part, env) or " " for part in node.values)
    if isinstance(node, ast.FormattedValue):
        return static_str(node.value, env)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = static_str(node.left, env), static_str(node.right, env)
        return left + right if left is not None and right is not None else None
    if isinstance(node, ast.Attribute) and node.attr == "pattern":  # `RE.pattern`, `re.compile().`
        base = node.value
        arg = call_pattern(base) if isinstance(base, ast.Call) else None
        value = static_str(arg, env) if arg else env.get(f"{getattr(base, 'id', '')}.pattern")
    else:
        value = env.get(node.id) if isinstance(node, ast.Name) else join_str(node, env)
    return value if isinstance(value, str) else None


def call_pattern(node: ast.Call) -> ast.expr | None:
    """First positional argument, else the `pattern=` keyword, of a call."""
    kw = (k.value for k in node.keywords if k.arg == "pattern")
    return node.args[0] if node.args else next(kw, None)


def join_str(node: ast.AST, env: Env) -> str | None:
    """`"sep".join(<static strings>)`, e.g. a mega-alternation built from a word list."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    sep = static_str(node.func.value, env) if node.func.attr == "join" else None
    return None if sep is None or len(node.args) != 1 else sep.join(str_items(node.args[0], env))


def str_items(node: ast.AST, env: Env) -> tuple[str, ...]:
    """Static strings held by a literal collection (dict: keys), a constant name or one value."""
    if isinstance(node, ast.Tuple | ast.List | ast.Set | ast.Dict):
        elts = node.keys if isinstance(node, ast.Dict) else node.elts
        found = (static_str(elt, env) for elt in elts if elt is not None)
        return tuple(text for text in found if text is not None)
    bound = env.get(node.id) if isinstance(node, ast.Name) else None
    if isinstance(bound, tuple):
        return bound
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
        return str_items(node.args[0], env) if node.func.id in COLLECTION_CALLS else ()
    single = static_str(node, env)
    if single is None and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return str_items(node.left, env) + str_items(node.right, env)  # `_A + _B` tables
    return () if single is None else (single,)


def bind(stmts: Iterable[ast.AST], env: Env) -> Env:
    """`NAME = <static string or collection of them>` bindings of `stmts`, on top of `env`; also
    `NAME.pattern` (first argument of `NAME = f("..")`) so `RE.pattern` resolves."""
    env = dict(env)
    for stmt in stmts:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target, value = stmt.target, stmt.value
        else:
            continue
        text = static_str(value, env) if isinstance(target, ast.Name) else None
        bound = text if text is not None else str_items(value, env)
        if isinstance(target, ast.Name) and (text is not None or bound):
            env[target.id] = bound
        arg = call_pattern(value) if isinstance(value, ast.Call) else None
        if isinstance(target, ast.Name) and arg is not None:
            pattern = static_str(arg, env)
            if pattern is not None:
                env[f"{target.id}.pattern"] = pattern
    return env


def module_env(tree: ast.Module) -> Env:
    return bind(tree.body, {})


def scoped_envs(nodes: list[ast.AST], env: Env) -> dict[int, Env]:
    """id(node) -> env of the innermost function that binds static strings locally."""

    def scope_stmts(body: list[ast.stmt]) -> Iterator[ast.AST]:  # nested defs excluded
        for stmt in (s for s in body if not isinstance(s, _DOC_OWNERS)):
            yield stmt
            for name in ("body", "orelse", "finalbody", "handlers"):
                yield from scope_stmts(getattr(stmt, name, []))

    out: dict[int, Env] = {}
    for fn in (n for n in nodes if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)):
        outer = out.get(id(fn), env)
        local = bind(scope_stmts(fn.body), outer)
        if local != outer:
            out.update(dict.fromkeys(map(id, all_nodes(fn)[1:]), local))
    return out


def all_nodes(tree: ast.AST) -> list[ast.AST]:
    """Breadth-first `ast.walk` order, minus Load/Store/Del context singletons."""
    return [node for node in ast.walk(tree) if not isinstance(node, ast.expr_context)]


def module_strings(nodes: list[ast.AST], env: Env, skip_docs: bool = False) -> Lines:
    """(line, text) of every static string expression, whole concatenations included."""
    bodies = (n.body for n in nodes if skip_docs and isinstance(n, _DOC_OWNERS))
    skip = {id(b[0].value) for b in bodies if b and isinstance(b[0], ast.Expr)}
    local, found = scoped_envs(nodes, env), set()
    for node in nodes:
        if id(node) not in skip and isinstance(node, _STRING_NODES):
            text = static_str(node, local.get(id(node), env))
            if text and text.strip():
                found.add((getattr(node, "lineno", 0), text))
    return sorted(found)


def check_leaks(root: Path, src_strings: Strings, add: AddFn) -> None:
    index, cache = load_leak_index(root), dict[str, str]()
    if index is None:
        if src_strings:
            add(f"leak:{LEAK_INDEX}:missing", 1, f"{LEAK_INDEX} is missing", {LEAK_INDEX})
        return

    def scan(path: str, streams: Iterable[tuple[list[str], list[int]]]) -> None:
        hits: dict[str, set[int]] = {}
        for words, lines in streams:
            for i, gram in enumerate(ngrams(words)):
                digest = cache.get(gram) or cache.setdefault(gram, gram_hash(gram))
                if digest in index:
                    hits.setdefault(digest, set()).add(lines[i])
        for digest, rows in sorted(hits.items()):
            detail = f"{path}:{min(rows)} leak hash {digest} on {len(rows)} line(s)"
            add(f"leak:{path}:{digest}", len(rows), detail, {path})

    for path, strings in src_strings.items():
        scan(path, ((w, [row] * len(w)) for row, text in strings for w in token_variants(text)))
    base = root / CONFIG_DIR
    configs = [p for p in base.rglob("*") if p.is_file() and p.suffix in CONFIG_EXTS]
    for path in sorted(p.relative_to(root).as_posix() for p in configs):
        # token streams run across lines (multi-line YAML values), raw and regex-blanked
        streams: list[tuple[list[str], list[int]]] = [([], []), ([], [])]
        text = (root / path).read_text(encoding="utf-8", errors="replace")
        for row, line in enumerate(text.splitlines(), 1):
            line = _UNICODE_ESCAPE.sub(lambda m: chr(int(m[1], 16)), line)
            for (words, lines), part in zip(
                streams, (line, _REGEX_NOISE.sub(" ", line)), strict=True
            ):
                found = tokens(part)
                words += found
                lines += [row] * len(found)
        scan(path, streams)


def re_call_test(nodes: list[ast.AST]) -> Callable[[ast.expr], bool]:
    """Predicate for `re.<fn>` callees, `import re as rx` / `from re import fn as f` included."""
    mods, funcs = {"re"}, set[str]()
    for node in nodes:
        if isinstance(node, ast.Import):
            mods.update(a.asname or a.name for a in node.names if a.name == "re")
        elif isinstance(node, ast.ImportFrom) and node.module == "re" and not node.level:
            funcs.update(a.asname or a.name for a in node.names if a.name in RE_FUNCS)

    def test(func: ast.expr) -> bool:
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            return func.value.id in mods and func.attr in RE_FUNCS
        return isinstance(func, ast.Name) and func.id in funcs

    return test


def loop_vars(nodes: list[ast.AST]) -> dict[str, list[ast.expr]]:
    """Loop / comprehension variable -> iterables. `sorted(T)`, `D.keys()` read as T, and
    `for k, v in D.items()` binds `k` to D's keys."""
    out: dict[str, list[ast.expr]] = {}
    for node in (n for n in nodes if isinstance(n, ast.comprehension | ast.For)):
        it, target = node.iter, node.target
        while isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and len(it.args) == 1:
            if it.func.id not in COLLECTION_CALLS:
                break
            it = it.args[0]
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and not it.args:
            first = target.elts[0] if isinstance(target, ast.Tuple) and target.elts else None
            if it.func.attr == "keys" or (it.func.attr == "items" and first is not None):
                it, target = it.func.value, first or target
        if isinstance(target, ast.Name):
            out.setdefault(target.id, []).append(it)
    return out


def regex_metrics(nodes: list[ast.AST], env: Env) -> dict[str, int]:
    """Per-file counts; `re` aliases and loop / comprehension variables are resolved."""
    out = {"regex_calls": 0, "regex_branches": 0, "regex_chars": 0}
    is_re, loops = re_call_test(nodes), loop_vars(nodes)
    local, matchers = scoped_envs(nodes, env), set[str]()

    def literals(node: ast.AST, scope: Env) -> Iterator[str]:  # with marks or >= 2 words
        sources = loops.get(node.id, [node]) if isinstance(node, ast.Name) else [node]
        found = (s for src in sources for s in str_items(src, scope))
        return (s for s in found if fold(s) != s.lower() or len(_WORD.findall(s)) > 1)

    for node in nodes:
        scope = local.get(id(node), env)
        if isinstance(node, ast.Compare) and any(
            isinstance(o, ast.In | ast.NotIn) for o in node.ops
        ):
            for operand in (node.left, *node.comparators):
                matchers.update(literals(operand, scope))
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if is_re(func):
            pattern = call_pattern(node)
            text = None if pattern is None else static_str(pattern, scope)
            out["regex_calls"] += 1
            out["regex_branches"] += 0 if text is None else len(split_alternatives(text)) - 1
            out["regex_chars"] += 0 if text is None else len(text)
        elif isinstance(func, ast.Attribute) and func.attr in STR_MATCHERS and node.args:
            matchers.update(literals(node.args[0], scope))
    return {**out, "vi_matcher_literals": len(matchers)}


def check_regex_ratchet(parsed: Parsed, add: AddFn) -> None:
    totals: dict[tuple[str, str], int] = {}
    files: dict[str, set[str]] = {}
    for path, (nodes, env) in parsed.items():
        if not path.startswith(SRC_PREFIX) or not path.endswith(".py"):
            continue
        pkg = path[len(SRC_PREFIX) :].split("/")[0] if path.count("/") > 2 else "_root"
        files.setdefault(pkg, set()).add(path)
        for metric, value in regex_metrics(nodes, env).items():
            totals[(metric, pkg)] = totals.get((metric, pkg), 0) + value
    for (metric, pkg), value in sorted(totals.items()):
        detail = f"{SRC_PREFIX}{pkg}: {metric} = {value} (ratchet: may only go down)"
        add(f"{metric}:{pkg}", value, detail, files[pkg])


def phrase_blob(texts: list[str]) -> str:
    return "\n".join(f" {' '.join(words)} " for text in texts for words in token_variants(text))


def grader_phrases(parsed: Parsed, legal: str) -> dict[str, str]:
    """hash16 -> normalised phrase of every long `|`-alternative in eval/grade string constants."""
    phrases: dict[str, str] = {}
    for path, (nodes, env) in parsed.items():
        texts = module_strings(nodes, env, skip_docs=True) if path.startswith(GRADE_PREFIX) else []
        for part in (part for _, text in texts for part in split_alternatives(text)):
            if _IDENTIFIER.fullmatch(part.strip()):
                continue  # enum values, field names: shared contract vocabulary
            words = tokens(_REGEX_NOISE.sub(" ", part))
            phrase = " ".join(words)
            long_enough = len(phrase) >= MIN_PHRASE_CHARS or len(words) >= MIN_PHRASE_WORDS
            if long_enough and f" {phrase} " not in legal:
                phrases[gram_hash(phrase)] = phrase
    return phrases


def imported_modules(nodes: list[ast.AST]) -> set[str]:
    """`import` / absolute `from` targets, plus `evidence_route.*` names in string constants."""
    modules: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            modules.update(_MODULE_NAME.findall(node.value))
    return modules


def eval_edges(path: str, name: str, nodes: list[ast.AST], known: set[str]) -> set[str]:
    """eval.* modules (and their packages) that `path` (module `name`) imports, relative too."""
    package = name if path.endswith("__init__.py") else name.rpartition(".")[0]
    targets: list[str] = []
    for node in nodes:
        if isinstance(node, ast.Import):
            targets += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            parts = package.split(".")
            base = ".".join([*parts[: len(parts) - node.level + 1], node.module or ""])
            base = base.strip(".") if node.level else node.module or ""
            targets += [base, *(f"{base}.{alias.name}" for alias in node.names)]
    found = {".".join(t.split(".")[:i]) for t in targets for i in range(1, t.count(".") + 2)}
    return found & known - {name}


def check_grader_imports(trees: dict[str, list[ast.AST]], add: AddFn) -> None:
    """Flag evidence_route.* imports outside the allowlist reachable from each eval/grade file."""
    paths = {p.removesuffix(".py").replace("/", ".").removesuffix(".__init__"): p for p in trees}
    edges = {p: eval_edges(p, m, trees[p], set(paths)) for m, p in paths.items()}
    ours = re.compile(r"evidence_route(\..+)?")
    bad = {p: sorted(m for m in imported_modules(n) if ours.fullmatch(m)) for p, n in trees.items()}
    for start in sorted(p for p in trees if p.startswith(GRADE_PREFIX)):
        seen, todo = {start}, [start]
        while todo:
            fresh = {paths[mod] for mod in edges[todo.pop()]} - seen
            seen |= fresh
            todo += fresh
        for via in sorted(seen):
            for module in (m for m in bad[via] if m not in GRADER_IMPORT_ALLOWLIST):
                detail = f"{start}: eval/grade reaches {module} via {via} (not in the allowlist)"
                add(f"grader_import:{start}:{module}", 1, detail, {start, via})


def check_grader(root: Path, parsed: Parsed, src_strings: Strings, add: AddFn) -> None:
    phrases = grader_phrases(parsed, phrase_blob(legal_strings(root)))
    if not phrases or not src_strings:
        return
    paths = list(src_strings)
    chunks = [phrase_blob([t for _, t in s]) + "\n" for s in src_strings.values()]
    offsets = [0, *itertools.accumulate(map(len, chunks))][:-1]
    blob = "".join(chunks)
    for digest, phrase in sorted(phrases.items()):
        needle, seen = f" {phrase} ", set()
        pos = blob.find(needle)
        while pos != -1:
            seen.add(paths[bisect.bisect_right(offsets, pos) - 1])
            pos = blob.find(needle, pos + 1)
        for path in sorted(seen):
            detail = f"{path}: shares eval/grade phrase {digest} with the grader"
            add(f"grader_coupling:{path}:{digest}", 1, detail, {path})


def check(root: Path, trees: dict[str, ast.Module], add: AddFn) -> None:
    """Run the three v3 gates over the ASTs `quality_gates` already parsed (one walk each)."""
    walked = {p: all_nodes(t) for p, t in trees.items() if p.startswith(("src/", "eval/"))}
    keep = ("src/", GRADE_PREFIX)
    parsed: Parsed = {p: (walked[p], module_env(t)) for p, t in trees.items() if p.startswith(keep)}
    src_strings = {p: module_strings(n, env) for p, (n, env) in parsed.items() if p[:4] == "src/"}
    check_leaks(root, src_strings, add)
    check_regex_ratchet(parsed, add)
    check_grader_imports({p: n for p, n in walked.items() if p.startswith("eval/")}, add)
    check_grader(root, parsed, src_strings, add)


def v3_subset(baseline: dict[str, int]) -> dict[str, int]:
    return {k: v for k, v in baseline.items() if k.startswith(V3_KEY_PREFIXES)}
