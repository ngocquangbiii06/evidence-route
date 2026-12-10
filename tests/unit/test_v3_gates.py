"""v3 anti-patching gates: leak index, regex/matcher ratchet, grader independence."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts import build_leak_index as builder
from tools import v3_gates as v3

ROOT = Path(__file__).resolve().parents[2]
GATES = ROOT / "tools" / "quality_gates.py"
# Synthetic query (not from any dataset); its folded words must never appear in gate output.
QUERY = "Hạn mức chuyển khoản liên ngân hàng tối đa mỗi ngày của khách hàng là bao nhiêu?"
SECRET_WORDS = ("chuyen", "khoan", "lien", "ngan")
LEGAL = {
    "passages": [
        {"ref": "X:1", "quote": "Hạn mức chuyển khoản liên ngân hàng do tổ chức quy định."}
    ]
}


def put(root: Path, rel: str, text: str) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(text.encode("utf-8"))


def seed_index(root: Path, legal: dict | None = None) -> dict:
    put(root, "eval/datasets/dev.jsonl", json.dumps({"query": QUERY}, ensure_ascii=False) + "\n")
    put(root, v3.LEGAL_CHUNKS, json.dumps(legal or {"passages": []}, ensure_ascii=False))
    index = builder.build_index(root)
    put(root, v3.LEAK_INDEX, builder.render(index))
    return index


def run_gates(root: Path, files: dict[str, str]) -> dict[str, tuple[int, str]]:
    for rel, text in files.items():
        put(root, rel, text)
    trees = {rel: ast.parse(text) for rel, text in files.items() if rel.endswith(".py")}
    found: dict[str, tuple[int, str]] = {}
    v3.check(root, trees, lambda key, value, detail, _paths: found.update({key: (value, detail)}))
    return found


def metrics(code: str) -> dict[str, int]:
    tree = ast.parse(code)
    return v3.regex_metrics(v3.all_nodes(tree), v3.module_env(tree))


def leak_keys(found: dict[str, tuple[int, str]], prefix: str) -> list[str]:
    return [k for k in found if k.startswith(f"leak:{prefix}")]


# 1. Leak gate --------------------------------------------------------------------------------


def test_static_concat_fstring_and_regex_spellings_are_caught_without_text(tmp_path: Path) -> None:
    seed_index(tmp_path)
    found = run_gates(
        tmp_path,
        {
            "src/evidence_route/a/concat.py": 'A = "hạn mức chuyển " + "khoản liên ngân hàng"\n',
            "src/evidence_route/a/fstr.py": 'B = f"{x} chuyển khoản liên ngân hàng tối đa"\n',
            "src/evidence_route/a/rx.py": (
                'import re\nC = re.compile(r"(?:khoản)\\s+liên\\s+ngân\\b\\s+hàng\\s+tối\\s+đa")\n'
            ),
            "src/evidence_route/a/clean.py": 'D = "hạn mức giao dịch thẻ tín dụng nội địa"\n',
        },
    )
    for name in ("concat", "fstr", "rx"):
        assert leak_keys(found, f"src/evidence_route/a/{name}.py"), name
    assert not leak_keys(found, "src/evidence_route/a/clean.py")
    for key, (_, detail) in found.items():
        assert not any(word in f"{key} {detail}".lower() for word in SECRET_WORDS)


def test_config_json_and_multiline_yaml_values_are_caught(tmp_path: Path) -> None:
    seed_index(tmp_path)
    found = run_gates(
        tmp_path,
        {
            "configs/presets.json": json.dumps({"q": QUERY}, ensure_ascii=False),
            "configs/escaped.json": json.dumps({"q": QUERY}),
            "configs/agents.yaml": "hint: >\n  liên ngân hàng tối\n  đa mỗi ngày của\n",
            "configs/other.yml": "hint: hạn mức thẻ ghi nợ\n",
        },
    )
    for name in ("presets.json", "escaped.json", "agents.yaml"):
        assert leak_keys(found, f"configs/{name}"), name
    assert not leak_keys(found, "configs/other.yml")
    yaml_key = leak_keys(found, "configs/agents.yaml")[0]
    assert found[yaml_key][1].startswith("configs/agents.yaml:2 ")


def test_legal_corpus_ngrams_are_excluded_from_the_index(tmp_path: Path) -> None:
    index = seed_index(tmp_path, LEGAL)
    words = v3.tokens(QUERY)
    legal_gram, query_only = " ".join(words[:6]), " ".join(words[4:10])
    assert v3.gram_hash(legal_gram) not in index["hashes"]
    assert v3.gram_hash(query_only) in index["hashes"]
    assert index["sources"] == ["eval/datasets/dev.jsonl"] and index["ngram_words"] == 6
    found = run_gates(tmp_path, {"src/evidence_route/a/law.py": f'L = "{legal_gram}"\n'})
    assert not leak_keys(found, "src/")
    rendered = builder.render(index)
    assert json.loads(rendered) == index and QUERY not in rendered


def test_missing_index_fails_when_src_exists(tmp_path: Path) -> None:
    found = run_gates(tmp_path, {"src/evidence_route/a/m.py": 'X = "x"\n'})
    assert f"leak:{v3.LEAK_INDEX}:missing" in found


# 2. Regex / matcher ratchet ------------------------------------------------------------------


def test_mega_alternation_and_longer_patterns_grow_without_new_calls() -> None:
    base = metrics('import re\nP = re.compile("foo|bar")\n')
    wider = metrics('import re\nP = re.compile("foo|bar|baz")\n')
    joined = metrics('import re\nW = ("foo", "bar", "baz", "qux")\nP = re.compile("|".join(W))\n')
    longer = metrics('import re\nP = re.compile("foo|barbarbar")\n')
    escaped = metrics('import re\nP = re.compile(r"foo\\|[a|b]")\n')
    assert base["regex_calls"] == wider["regex_calls"] == joined["regex_calls"] == 1
    assert (base["regex_branches"], wider["regex_branches"], joined["regex_branches"]) == (1, 2, 3)
    assert longer["regex_chars"] > base["regex_chars"] and longer["regex_branches"] == 1
    assert escaped["regex_branches"] == 0


def test_str_matchers_replacing_regex_are_counted() -> None:
    code = (
        'K = ("hai từ", "ba từ nữa")\n'
        'a = "cụm tiếng việt" in query\n'
        'b = query.find("cụm tiếng việt")\n'
        'c = query.startswith(K) or "legal" in query or query.endswith("x")\n'
        'd = query.count("two words") + query.index("đơn")\n'
    )
    assert metrics(code)["vi_matcher_literals"] == 5
    assert metrics('a = "legal" in q\nb = q.find("x")\n')["vi_matcher_literals"] == 0


def test_package_ratchet_keys_are_per_top_level_package(tmp_path: Path) -> None:
    seed_index(tmp_path)
    found = run_gates(
        tmp_path,
        {
            "src/evidence_route/legal/a.py": 'import re\nre.search("a|b", s)\n',
            "src/evidence_route/legal/sub/b.py": 'import re\nre.sub("c", "", s)\n',
            "src/evidence_route/routing/c.py": 'ok = "hai từ" in s\n',
        },
    )
    assert found["regex_calls:legal"][0] == 2 and found["regex_branches:legal"][0] == 1
    assert found["vi_matcher_literals:routing"][0] == 1 and "regex_calls:routing" in found


# 3. Grader independence ----------------------------------------------------------------------


def test_grader_phrases_shared_with_src_are_caught(tmp_path: Path) -> None:
    seed_index(tmp_path, LEGAL)
    grade = (
        '"""Docstring cụm mới bốn từ dài is ignored."""\n'
        'P = _t("x|cụm mới bốn từ dài|y")\n'
        'Q = _t("hạn mức chuyển khoản liên ngân hàng")\n'
        'R = "expected_status_needs_clarification"\n'
    )
    src = 'S = "Câu có Cụm  mới bốn từ dài ở giữa"\nT = "x y"\nU = "liên ngân hàng"\n'
    src += 'V = "expected_status_needs_clarification"\n'
    found = run_gates(tmp_path, {"eval/grade/g.py": grade, "src/evidence_route/a/s.py": src})
    coupled = [k for k in found if k.startswith("grader_coupling:")]
    phrase_id = v3.gram_hash("cum moi bon tu dai")
    assert coupled == [f"grader_coupling:src/evidence_route/a/s.py:{phrase_id}"]
    assert "cum moi" not in found[coupled[0]][1]


def test_grader_imports_outside_the_allowlist_are_caught(tmp_path: Path) -> None:
    grade = (
        "from evidence_route.contracts import FinalResponse\n"
        "from evidence_route.routing import keyword\n"
        "import evidence_route.policy.clarify\n"
        'mod = importlib.import_module("evidence_route.rules.ewallet")\n'
    )
    found = run_gates(tmp_path, {"eval/grade/g.py": grade})
    bad = sorted(k.rsplit(":", 1)[1] for k in found if k.startswith("grader_import:"))
    assert bad == [
        "evidence_route.policy.clarify",
        "evidence_route.routing",
        "evidence_route.rules.ewallet",
    ]


# 4. Wiring into quality_gates (subprocess, git repo) -----------------------------------------


def git(repo: Path, *args: str) -> str:
    cmd = [
        "git",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "user.email=g@example.com",
        "-c",
        "user.name=G",
    ]
    done = subprocess.run([*cmd, *args], cwd=repo, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def gate(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "ALLOW_LARGE_COMMIT"}
    return subprocess.run(
        [sys.executable, str(GATES), *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_quality_gates_reports_hash_only_and_anchors_v3_keys(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q", "-b", "main")
    put(tmp_path, "pyproject.toml", "[tool.ruff]\nline-length = 100\n")
    put(tmp_path, "src/evidence_route/a/m.py", 'X = "ok"\n')
    seed_index(tmp_path)
    assert gate(tmp_path, "check", "--write-baseline").returncode == 0
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "pre-v3 baseline")
    pre_v3 = git(tmp_path, "rev-parse", "HEAD")
    put(
        tmp_path,
        "src/evidence_route/a/m.py",
        'import re\n\nX = "hạn mức chuyển " + "khoản liên ngân hàng"\nre.search("a|b", X)\n',
    )
    failed = gate(tmp_path, "check")
    assert failed.returncode == 1 and "leak hash" in failed.stdout
    assert not any(word in failed.stdout.lower() for word in SECRET_WORDS)
    assert gate(tmp_path, "check", "--write-baseline").returncode == 0
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "v3 baseline")
    assert gate(tmp_path, "check", "--base-ref", pre_v3).returncode == 0
    data = json.loads((tmp_path / "quality_baseline.json").read_text(encoding="utf-8"))
    data["regex_calls:a"] += 5
    put(tmp_path, "quality_baseline.json", json.dumps(data))
    tampered = gate(tmp_path, "check", "--base-ref", pre_v3)
    assert tampered.returncode == 1 and "baseline-tamper: regex_calls:a" in tampered.stdout


# 5. Rebuilt leak index vs code older than --base-ref ----------------------------------------

OLD_CODE = 'import re\n\nX = "hạn mức chuyển khoản liên ngân hàng"\nre.search("a|b", X)\n'
UNRELATED = "Tổng số tiền đã chi cho văn phòng phẩm trong quý vừa qua là bao nhiêu?"


def v21_base(root: Path) -> str:
    """A committed base whose leak index lacks QUERY although m.py already spells it."""
    git(root, "init", "-q", "-b", "main")
    put(root, "pyproject.toml", "[tool.ruff]\nline-length = 100\n")
    put(root, "src/evidence_route/a/m.py", OLD_CODE)
    put(root, "eval/datasets/dev.jsonl", json.dumps({"query": UNRELATED}, ensure_ascii=False))
    put(root, v3.LEGAL_CHUNKS, json.dumps({"passages": []}))
    put(root, v3.LEAK_INDEX, builder.render(builder.build_index(root)))
    assert gate(root, "check", "--write-baseline").returncode == 0
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "v2.1 base")
    return git(root, "rev-parse", "HEAD")


def rebuild_with_query(root: Path) -> None:
    put(root, "eval/datasets/dev_v3_tune.jsonl", json.dumps({"query": QUERY}, ensure_ascii=False))
    put(root, v3.LEAK_INDEX, builder.render(builder.build_index(root)))
    assert gate(root, "check", "--write-baseline").returncode == 0


def test_rebuilt_index_may_ratchet_a_hit_that_base_ref_code_already_had(tmp_path: Path) -> None:
    base = v21_base(tmp_path)
    rebuild_with_query(tmp_path)
    data = json.loads((tmp_path / "quality_baseline.json").read_text(encoding="utf-8"))
    assert any(k.startswith("leak:src/evidence_route/a/m.py:") for k in data)
    ok = gate(tmp_path, "check", "--base-ref", base)
    assert ok.returncode == 0, ok.stdout


def test_rebuilt_index_cannot_launder_a_phrase_added_after_base_ref(tmp_path: Path) -> None:
    base = v21_base(tmp_path)
    put(tmp_path, "src/evidence_route/a/m.py", 'X = "ok"\n')
    git(tmp_path, "commit", "-q", "-am", "drop the phrase before the rebuild")
    base = git(tmp_path, "rev-parse", "HEAD") if base else base
    put(tmp_path, "src/evidence_route/a/m.py", OLD_CODE)
    put(tmp_path, "src/evidence_route/b/new.py", 'Y = "hạn mức chuyển khoản liên ngân hàng"\n')
    rebuild_with_query(tmp_path)
    tampered = gate(tmp_path, "check", "--base-ref", base)
    assert tampered.returncode == 1
    for path in ("src/evidence_route/a/m.py", "src/evidence_route/b/new.py"):
        assert f"baseline-tamper: leak:{path}:" in tampered.stdout
    assert not any(word in tampered.stdout.lower() for word in SECRET_WORDS)


# 6. Bypass counter-examples (W0 review round 1) ---------------------------------------------


def test_function_scope_constant_names_are_resolved(tmp_path: Path) -> None:
    seed_index(tmp_path)
    found = run_gates(
        tmp_path,
        {
            "src/evidence_route/a/scoped.py": (
                'def f():\n    left = "hạn mức chuyển "\n    right = "khoản liên ngân hàng"\n'
                "    return left + right\n"
            ),
            "src/evidence_route/a/fjoin.py": (
                'def g():\n    a = "chuyển khoản liên"\n    return f"{a} ngân hàng tối đa"\n'
            ),
        },
    )
    assert leak_keys(found, "src/evidence_route/a/scoped.py")
    assert leak_keys(found, "src/evidence_route/a/fjoin.py")


def test_re_aliases_count_like_plain_re_calls() -> None:
    plain = metrics('import re\nre.search("a|b", x)\n')
    assert plain["regex_calls"] == 1 and plain["regex_branches"] == 1
    for code in (
        'import re as rx\nrx.search("a|b", x)\n',
        'from re import search\nsearch("a|b", x)\n',
        'from re import compile as c\nc("a|b")\n',
    ):
        assert metrics(code) == plain, code


def test_matcher_literals_behind_loop_variables_are_counted() -> None:
    direct = 'def f(t):\n    return "cụm hai từ" in t or "chuyển khoản" in t\n'
    assert metrics(direct)["vi_matcher_literals"] == 2
    for code in (
        'KEYS = ("cụm hai từ", "chuyển khoản")\ndef f(t):\n    return any(k in t for k in KEYS)\n',
        'def f(t):\n    return any(t.find(k) >= 0 for k in ("cụm hai từ", "chuyển khoản"))\n',
        'def f(t):\n    keys = {"cụm hai từ": 1, "chuyển khoản": 2}\n    for k in keys:\n'
        "        if t.startswith(k):\n            return True\n",
    ):
        assert metrics(code)["vi_matcher_literals"] == 2, code


def test_csv_config_files_are_scanned(tmp_path: Path) -> None:
    seed_index(tmp_path)
    found = run_gates(tmp_path, {"configs/bi_demo/notes.csv": f"id,text\n1,{QUERY}\n"})
    assert leak_keys(found, "configs/bi_demo/notes.csv")


def test_grader_imports_are_followed_through_eval_modules(tmp_path: Path) -> None:
    found = run_gates(
        tmp_path,
        {
            "eval/grade/a.py": "from eval.common import helper\n",
            "eval/common/__init__.py": "",
            "eval/common/helper.py": "from .deep import x\n",
            "eval/common/deep.py": "import evidence_route.orchestrator.engine\n",
            "eval/grade/b.py": "from evidence_route.contracts import PolicyInput\n",
        },
    )
    assert "grader_import:eval/grade/a.py:evidence_route.orchestrator.engine" in found
    assert not any(key.startswith("grader_import:eval/grade/b.py") for key in found)
    assert not any(key.startswith("grader_import:eval/common/") for key in found)


def test_quality_gates_fails_when_the_leak_index_drops_a_hash(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q", "-b", "main")
    put(tmp_path, "pyproject.toml", "[tool.ruff]\nline-length = 100\n")
    put(tmp_path, "src/evidence_route/a/m.py", 'X = "ok"\n')
    index = seed_index(tmp_path)
    assert gate(tmp_path, "check", "--write-baseline").returncode == 0
    assert gate(tmp_path, "check").returncode == 0
    put(tmp_path, v3.LEAK_INDEX, builder.render({**index, "hashes": index["hashes"][1:]}))
    failed = gate(tmp_path, "check")
    assert failed.returncode == 1 and "FAIL leak-index-stale" in failed.stdout
    assert gate(tmp_path, "check", "--write-baseline").returncode == 1


# 7. Bypass counter-examples (W2-R1c: `<RE>.pattern` composition, comprehension phrase tables) -


def test_compiled_pattern_attribute_is_measured_inside_composed_regexes() -> None:
    base = 'import re\nFOO_RE = re.compile(r"a|b|c")\n'
    plain = metrics(base + 'BAR_RE = re.compile(r"(?:a|b|c)|d")\n')
    composed = metrics(base + 'BAR_RE = re.compile(rf"(?:{FOO_RE.pattern})|d")\n')
    assert composed == plain and plain["regex_branches"] == 5  # 2 (FOO) + 3 (BAR)
    inline = 'import re\nBAR = re.compile(rf"(?:{re.compile("a|b|c").pattern})|d")\n'
    direct = metrics(inline)
    assert direct["regex_branches"] == 5 and direct["regex_chars"] == plain["regex_chars"]
    scoped = metrics(
        "import re\ndef f():\n"
        '    foo = re.compile(r"a|b|c")\n    return re.compile(rf"(?:{foo.pattern})|d")\n'
    )
    assert scoped["regex_branches"] == 5


def test_leak_gate_sees_phrases_only_assembled_through_pattern(tmp_path: Path) -> None:
    seed_index(tmp_path)
    found = run_gates(
        tmp_path,
        {
            "src/evidence_route/a/composed.py": (
                "import re\n"
                'HEAD_RE = re.compile(r"chuyển khoản liên")\n'
                'FULL_RE = re.compile(rf"(?:{HEAD_RE.pattern})\\s+ngân\\s+hàng\\s+tối\\s+đa")\n'
            ),
            "src/evidence_route/a/clean.py": (
                'import re\nHEAD_RE = re.compile(r"thẻ tín dụng")\n'
                'FULL_RE = re.compile(rf"(?:{HEAD_RE.pattern})\\s+nội\\s+địa\\s+quốc\\s+tế")\n'
            ),
        },
    )
    assert leak_keys(found, "src/evidence_route/a/composed.py")
    assert not leak_keys(found, "src/evidence_route/a/clean.py")


def test_matcher_literals_behind_phrase_tables_are_counted() -> None:
    table = '_VI = ("cụm hai từ", "chuyển khoản")\n'
    for body in (
        "any(p in t for p in _VI)",
        "any(t.find(p) >= 0 for p in _VI)",
        "[p for p in _VI if t.startswith(p)]",
        "{p for p in sorted(_VI) if p in t}",
        "any(p in t for p in _VI + ())",
    ):
        assert metrics(f"{table}def f(t):\n    return {body}\n")["vi_matcher_literals"] == 2, body
    pairs = '_VI = {"cụm hai từ": 1, "chuyển khoản": 2}\n'
    for body in ("any(p in t for p, _ in _VI.items())", "any(p in t for p in _VI.keys())"):
        assert metrics(f"{pairs}def f(t):\n    return {body}\n")["vi_matcher_literals"] == 2, body
    local = (
        'def f(t):\n    _VI = ("cụm hai từ", "chuyển khoản")\n    return any(p in t for p in _VI)\n'
    )
    assert metrics(local)["vi_matcher_literals"] == 2
    ascii_only = '_A = ("abc", "def")\ndef f(t):\n    return any(p in t for p in _A)\n'
    assert metrics(ascii_only)["vi_matcher_literals"] == 0
