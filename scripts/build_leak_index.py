"""Build (or `--check`: exit 1 if stale) eval/datasets/leak_index.json via v3_gates.index_hashes."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
gates = importlib.import_module("tools.v3_gates")

HASHES_PER_LINE = 64


def build_index(root: Path) -> dict:
    sources, hashes = gates.index_hashes(root)
    head = {"version": 1, "ngram_words": gates.NGRAM_WORDS, "hash": f"sha256[:{gates.HASH_HEX}]"}
    return {**head, "sources": sources, "hashes": hashes}


def render(index: dict) -> str:
    """Compact JSON: header fields one per line, hashes packed HASHES_PER_LINE per line."""
    hashes, step = index["hashes"], HASHES_PER_LINE
    rows = [json.dumps(hashes[i : i + step])[1:-1] for i in range(0, len(hashes), step)]
    head = [f" {json.dumps(k)}: {json.dumps(v)}," for k, v in index.items() if k != "hashes"]
    body = ",\n".join(f"  {row}" for row in rows)
    return "{\n" + "\n".join(head) + '\n "hashes": [\n' + body + "\n ]\n}\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the index is stale")
    target, text = ROOT / gates.LEAK_INDEX, render(build_index(ROOT))
    if parser.parse_args(argv).check:
        ok = target.is_file() and target.read_text(encoding="utf-8") == text
        print(f"leak-index: {'up to date' if ok else 'STALE, rerun the builder'}")
        return 0 if ok else 1
    target.write_bytes(text.encode("utf-8"))
    print(f"leak-index: {len(json.loads(text)['hashes'])} hashes -> {gates.LEAK_INDEX}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
