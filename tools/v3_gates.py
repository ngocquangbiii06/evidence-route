"""v3 anti-patching gates (stdlib only), run by `quality_gates.py check` on its parsed ASTs.

Ratchet keys (recorded in quality_baseline.json like every other gate; new keys or larger
values fail):
  leak:<path>:<hash16>             a 6-word n-gram of a builder query (leak_index.json) occurs
                                   in a src/ string constant or a configs/ file. Only the
                                   hash id and line are reported, never the text.
  regex_calls:<pkg>                `re.<fn>(...)` calls in src/evidence_route/<pkg>
  regex_branches:<pkg>             `|` alternatives (unescaped, outside `[...]`) of static patterns
  regex_chars:<pkg>                characters of static patterns passed to `re.<fn>`
  vi_matcher_literals:<pkg>        distinct Vietnamese or multi-word literals per file used in
                                   `in` / `not in`, .find/.rfind/.index/.startswith/.endswith/.count
  grader_coupling:<path>:<hash16>  an eval/grade phrase (>= 18 chars or >= 4 words, legal corpus
                                   phrases excluded) also occurs in a string constant of <path>
  grader_import:<path>:<module>    eval/grade imports evidence_route.* outside the allowlist
Static strings include implicit/explicit concatenation, f-string constant parts, `sep.join(...)`
and module-level constant names; regex syntax (`\\s+`, `\\b`, `(?:`, `[...]`) is blanked before
tokenising so it cannot split a phrase.
"""

from __future__ import annotations

import ast
import bisect
import functools
import hashlib
import json
import re
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import Path

AddFn = Callable[[str, int, str, set[str]], None]
Env = dict[str, str | tuple[str, ...]]
Strings = dict[str, list[tuple[int, str]]]
Parsed = dict[str, tuple[list[ast.AST], Env]]

LEAK_INDEX = "eval/datasets/leak_index.json"
LEGAL_CHUNKS = "data/replay/legal_chunks.json"
SRC_PREFIX = "src/evidence_route/"
GRADE_PREFIX = "eval/grade/"
CONFIG_DIR = "configs"
CONFIG_EXTS = (".json", ".yaml", ".yml")
NGRAM_WORDS = 6
HASH_HEX = 16
MIN_PHRASE_CHARS = 18
MIN_PHRASE_WORDS = 4
RE_FUNCS = frozenset(
    {"compile", "search", "match", "fullmatch", "sub", "subn", "findall", "finditer", "split"}
)
STR_MATCHERS = frozenset({"find", "rfind", "index", "startswith", "endswith", "count"})
COLLECTION_CALLS = frozenset({"frozenset", "set", "tuple", "list", "sorted"})
# Modules eval/grade may import from the system under test (locked at v3 W0-1).
GRADER_IMPORT_ALLOWLIST = frozenset(
    {
        "evidence_route.contracts",
        "evidence_route.shared.stdio",
        "evidence_route.shared.text_norm",
        "evidence_route.shared.tool_registry",
    }
)
V3_KEY_PREFIXES = (
    "leak:",
    "regex_calls:",
    "regex_branches:",
    "regex_chars:",
    "vi_matcher_literals:",
    "grader_coupling:",
    "grader_import:",
)

_TOKEN = re.compile(r"[a-z0-9]+")
_WORD = re.compile(r"[^\W\d_]+")
_IDENTIFIER = re.compile(r"[A-Za-z0-9_.:/-]+")
_MARKS = re.compile("[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f]")
_UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
_DOC_OWNERS = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_STRING_NODES = (ast.Constant, ast.JoinedStr, ast.BinOp, ast.Call)
_MODULE_NAME = re.compile(r"evidence_route(?:\.\w+)+")
_REGEX_NOISE = re.compile(
    r"\(\?(?:[:=!>]|<[=!]|P?<\w+>)|\\[A-Za-z]|\[\^?(?:\\.|[^\]\\])*\]|\{\d*,?\d*\}|[\\()?*+|^$]"
)


# Text normalisation ---------------------------------------------------------------------------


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
    for i in range(len(words) - size + 1):
        yield " ".join(words[i : i + size])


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
        if ch == "[":
            in_class = True
        elif ch == "]":
            in_class = False
        elif ch == "|" and not in_class:
            parts.append(pattern[start:i])
            start = i + 1
        i += 1
    parts.append(pattern[start:])
    return parts


def json_strings(data: object) -> Iterator[str]:
    if isinstance(data, str):
        yield data
    elif isinstance(data, dict):
        for value in data.values():
            yield from json_strings(value)
    elif isinstance(data, list):
        for value in data:
            yield from json_strings(value)


def legal_strings(root: Path) -> list[str]:
    path = root / LEGAL_CHUNKS
    if not path.is_file():
        return []
    return list(json_strings(json.loads(path.read_text(encoding="utf-8"))))


# Static strings from the AST -----------------------------------------------------------------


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
    if isinstance(node, ast.Name):
        value = env.get(node.id)
        return value if isinstance(value, str) else None
    return join_str(node, env) if isinstance(node, ast.Call) else None


def join_str(node: ast.Call, env: Env) -> str | None:
    """`"sep".join(<static strings>)`, e.g. a mega-alternation built from a word list."""
    func = node.func
    if not isinstance(func, ast.Attribute) or func.attr != "join" or len(node.args) != 1:
        return None
    sep = static_str(func.value, env)
    return None if sep is None else sep.join(str_items(node.args[0], env))


def str_items(node: ast.AST, env: Env) -> tuple[str, ...]:
    """Static strings held by a literal collection, a constant name or a single expression."""
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        found = (static_str(elt, env) for elt in node.elts)
        return tuple(text for text in found if text is not None)
    bound = env.get(node.id) if isinstance(node, ast.Name) else None
    if isinstance(bound, tuple):
        return bound
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
        return str_items(node.args[0], env) if node.func.id in COLLECTION_CALLS else ()
    single = static_str(node, env)
    return () if single is None else (single,)


def module_env(tree: ast.Module) -> Env:
    """Module-level `NAME = <static string or collection of them>` bindings, in order."""
    env: Env = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target, value = stmt.target, stmt.value
        else:
            continue
        if not isinstance(target, ast.Name):
            continue
        text = static_str(value, env)
        items = str_items(value, env) if text is None else ()
        if text is not None:
            env[target.id] = text
        elif items:
            env[target.id] = items
    return env


def all_nodes(tree: ast.AST) -> list[ast.AST]:
    """Breadth-first node list like `ast.walk`, minus Load/Store/Del context singletons."""
    out, i = [tree], 0
    while i < len(out):
        node, i = out[i], i + 1
        for name in node._fields:
            value = getattr(node, name, None)
            if isinstance(value, ast.AST) and not isinstance(value, ast.expr_context):
                out.append(value)
            elif isinstance(value, list):
                out.extend(v for v in value if isinstance(v, ast.AST))
    return out


def docstring_ids(nodes: list[ast.AST]) -> set[int]:
    owners = [n for n in nodes if isinstance(n, _DOC_OWNERS)]
    return {
        id(body[0].value)
        for body in (owner.body for owner in owners)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
    }


def module_strings(
    nodes: list[ast.AST], env: Env, skip_docs: bool = False
) -> list[tuple[int, str]]:
    """(line, text) of every static string expression, whole concatenations included."""
    skip = docstring_ids(nodes) if skip_docs else set()
    found: set[tuple[int, str]] = set()
    for node in nodes:
        if id(node) in skip or not isinstance(node, _STRING_NODES):
            continue
        text = static_str(node, env)
        if text and text.strip():
            found.add((getattr(node, "lineno", 0), text))
    return sorted(found)


# Gate 1: leak --------------------------------------------------------------------------------


class LeakScanner:
    def __init__(self, index: frozenset[str]) -> None:
        self.index = index
        self.cache: dict[str, str] = {}
        self.hits: dict[str, set[int]] = {}

    def scan(self, words: list[str], lines: list[int]) -> None:
        for i, gram in enumerate(ngrams(words)):
            digest = self.cache.get(gram)
            if digest is None:
                digest = self.cache[gram] = gram_hash(gram)
            if digest in self.index:
                self.hits.setdefault(digest, set()).add(lines[i])

    def flush(self, path: str, add: AddFn) -> None:
        for digest, lines in sorted(self.hits.items()):
            where = f"{path}:{min(lines)}"
            detail = f"{where} leak hash {digest} on {len(lines)} line(s) (builder query 6-gram)"
            add(f"leak:{path}:{digest}", len(lines), detail, {path})
        self.hits = {}


def load_leak_index(root: Path) -> frozenset[str] | None:
    path = root / LEAK_INDEX
    if not path.is_file():
        return None
    return frozenset(json.loads(path.read_text(encoding="utf-8"))["hashes"])


def config_files(root: Path) -> list[str]:
    base = root / CONFIG_DIR
    if not base.is_dir():
        return []
    found = (p for p in base.rglob("*") if p.is_file() and p.suffix in CONFIG_EXTS)
    return sorted(p.relative_to(root).as_posix() for p in found)


def scan_text_file(scanner: LeakScanner, text: str) -> None:
    """Token streams across lines (multi-line YAML values), raw and regex-blanked."""
    streams: list[tuple[list[str], list[int]]] = [([], []), ([], [])]
    for row, line in enumerate(text.splitlines(), 1):
        line = _UNICODE_ESCAPE.sub(lambda m: chr(int(m[1], 16)), line)
        for (words, lines), part in zip(streams, (line, _REGEX_NOISE.sub(" ", line)), strict=True):
            found = tokens(part)
            words += found
            lines += [row] * len(found)
    for words, lines in streams:
        scanner.scan(words, lines)


def scan_strings(scanner: LeakScanner, strings: list[tuple[int, str]]) -> None:
    for row, text in strings:
        for words in token_variants(text):
            scanner.scan(words, [row] * len(words))


def file_leak_hits(path: str, text: str, index: frozenset[str]) -> dict[str, int]:
    """Leak hash -> hit-line count of one file's text, as `check_leaks` reports it."""
    scanner = LeakScanner(index)
    if path.endswith(".py"):
        tree = ast.parse(text)
        scan_strings(scanner, module_strings(all_nodes(tree), module_env(tree)))
    else:
        scan_text_file(scanner, text)
    return {digest: len(lines) for digest, lines in scanner.hits.items()}


def check_leaks(root: Path, src_strings: Strings, add: AddFn) -> None:
    index = load_leak_index(root)
    if index is None:
        if src_strings:
            add(f"leak:{LEAK_INDEX}:missing", 1, f"{LEAK_INDEX} is missing", {LEAK_INDEX})
        return
    scanner = LeakScanner(index)
    for path, strings in src_strings.items():
        scan_strings(scanner, strings)
        scanner.flush(path, add)
    for path in config_files(root):
        scan_text_file(scanner, (root / path).read_text(encoding="utf-8", errors="replace"))
        scanner.flush(path, add)


# Gate 2: regex / matcher ratchet per package -------------------------------------------------


def package_of(path: str) -> str | None:
    if not path.startswith(SRC_PREFIX) or not path.endswith(".py"):
        return None
    head = path[len(SRC_PREFIX) :].split("/", 1)
    return head[0] if len(head) == 2 else "_root"


def is_matcher_literal(text: str) -> bool:
    has_marks = fold(text) != unicodedata.normalize("NFC", text).lower()
    return has_marks or len(_WORD.findall(text)) >= 2


def regex_pattern(node: ast.Call) -> ast.expr | None:
    if node.args:
        return node.args[0]
    return next((kw.value for kw in node.keywords if kw.arg == "pattern"), None)


def regex_metrics(nodes: list[ast.AST], env: Env) -> dict[str, int]:
    out = {"regex_calls": 0, "regex_branches": 0, "regex_chars": 0}
    matchers: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Compare) and any(
            isinstance(o, ast.In | ast.NotIn) for o in node.ops
        ):
            for operand in (node.left, *node.comparators):
                matchers.update(s for s in str_items(operand, env) if is_matcher_literal(s))
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        func = node.func
        if isinstance(func.value, ast.Name) and func.value.id == "re" and func.attr in RE_FUNCS:
            out["regex_calls"] += 1
            pattern = regex_pattern(node)
            text = None if pattern is None else static_str(pattern, env)
            out["regex_branches"] += 0 if text is None else len(split_alternatives(text)) - 1
            out["regex_chars"] += 0 if text is None else len(text)
        elif func.attr in STR_MATCHERS and node.args:
            matchers.update(s for s in str_items(node.args[0], env) if is_matcher_literal(s))
    out["vi_matcher_literals"] = len(matchers)
    return out


def check_regex_ratchet(parsed: Parsed, add: AddFn) -> None:
    totals: dict[tuple[str, str], int] = {}
    files: dict[str, set[str]] = {}
    for path, (nodes, env) in parsed.items():
        pkg = package_of(path)
        if pkg is None:
            continue
        files.setdefault(pkg, set()).add(path)
        for metric, value in regex_metrics(nodes, env).items():
            totals[(metric, pkg)] = totals.get((metric, pkg), 0) + value
    for (metric, pkg), value in sorted(totals.items()):
        detail = f"{SRC_PREFIX}{pkg}: {metric} = {value} (ratchet: may only go down)"
        add(f"{metric}:{pkg}", value, detail, files[pkg])


# Gate 3: grader independence -----------------------------------------------------------------


def phrase_blob(texts: list[str]) -> str:
    return "\n".join(
        " " + " ".join(words) + " " for text in texts for words in token_variants(text)
    )


def grader_phrases(parsed: Parsed, legal: str) -> dict[str, str]:
    """hash16 -> normalised phrase of every long `|`-alternative in eval/grade string constants."""
    phrases: dict[str, str] = {}
    for path, (nodes, env) in parsed.items():
        if not path.startswith(GRADE_PREFIX):
            continue
        for _, text in module_strings(nodes, env, skip_docs=True):
            for part in split_alternatives(text):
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


def check_grader_imports(parsed: Parsed, add: AddFn) -> None:
    for path, (nodes, _) in parsed.items():
        if not path.startswith(GRADE_PREFIX):
            continue
        for module in sorted(imported_modules(nodes)):
            ours = module == "evidence_route" or module.startswith("evidence_route.")
            if ours and module not in GRADER_IMPORT_ALLOWLIST:
                detail = f"{path}: eval/grade imports {module} (not in GRADER_IMPORT_ALLOWLIST)"
                add(f"grader_import:{path}:{module}", 1, detail, {path})


def check_grader(root: Path, parsed: Parsed, src_strings: Strings, add: AddFn) -> None:
    check_grader_imports(parsed, add)
    phrases = grader_phrases(parsed, phrase_blob(legal_strings(root)))
    if not phrases or not src_strings:
        return
    paths, offsets, chunks, size = [], [], [], 0
    for path, strings in src_strings.items():
        chunk = phrase_blob([text for _, text in strings]) + "\n"
        paths.append(path)
        offsets.append(size)
        chunks.append(chunk)
        size += len(chunk)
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


# Entry point ---------------------------------------------------------------------------------


def check(root: Path, trees: dict[str, ast.Module], add: AddFn) -> None:
    """Run the three v3 gates over the ASTs `quality_gates` already parsed (one walk each)."""
    parsed: Parsed = {
        path: (all_nodes(tree), module_env(tree))
        for path, tree in trees.items()
        if path.startswith(("src/", GRADE_PREFIX))
    }
    src_strings = {
        path: module_strings(nodes, env)
        for path, (nodes, env) in parsed.items()
        if path.startswith("src/")
    }
    check_leaks(root, src_strings, add)
    check_regex_ratchet(parsed, add)
    check_grader(root, parsed, src_strings, add)


def v3_subset(baseline: dict[str, int]) -> dict[str, int]:
    return {k: v for k, v in baseline.items() if k.startswith(V3_KEY_PREFIXES)}
