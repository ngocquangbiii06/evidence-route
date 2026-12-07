"""Build eval/datasets/leak_index.json for the v3 leak gate (tools/v3_gates.py).

The index holds only truncated SHA-256 ids of every 6-word n-gram (after `fold`) of the `query`
field of the builder-visible sets below; n-grams that also occur in the legal corpus
(data/replay/legal_chunks.json) are dropped so verbatim statute wording never counts as a leak.
Sealed sets (dev_check, dev_v3_check, test_v3, eval/private) are never read.

Usage:
  python scripts/build_leak_index.py          # rewrite the index
  python scripts/build_leak_index.py --check  # exit 1 if the index is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILDER_SETS = (
    "eval/datasets/dev.jsonl",
    "eval/datasets/dev_tune.jsonl",
    "eval/datasets/dev_v3_tune.jsonl",
)
HASHES_PER_LINE = 64
VERSION = 1


def _gates():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tools import v3_gates

    return v3_gates


def query_grams(path: Path) -> set[str]:
    gates = _gates()
    grams: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            grams.update(gates.ngrams(gates.tokens(json.loads(line)["query"])))
    return grams


def legal_grams(root: Path) -> set[str]:
    gates = _gates()
    grams: set[str] = set()
    for text in gates.legal_strings(root):
        grams.update(gates.ngrams(gates.tokens(text)))
    return grams


def build_index(root: Path) -> dict:
    gates = _gates()
    sources = [name for name in BUILDER_SETS if (root / name).is_file()]
    grams: set[str] = set()
    for name in sources:
        grams |= query_grams(root / name)
    kept = grams - legal_grams(root)
    return {
        "version": VERSION,
        "ngram_words": gates.NGRAM_WORDS,
        "hash": f"sha256[:{gates.HASH_HEX}]",
        "sources": sources,
        "hashes": sorted({gates.gram_hash(gram) for gram in kept}),
    }


def render(index: dict) -> str:
    """Compact JSON: header fields one per line, hashes packed HASHES_PER_LINE per line."""
    hashes = index["hashes"]
    rows = [
        ", ".join(json.dumps(h) for h in hashes[i : i + HASHES_PER_LINE])
        for i in range(0, len(hashes), HASHES_PER_LINE)
    ]
    head = [f" {json.dumps(k)}: {json.dumps(v)}," for k, v in index.items() if k != "hashes"]
    body = ",\n".join(f"  {row}" for row in rows)
    return "{\n" + "\n".join(head) + '\n "hashes": [\n' + body + "\n ]\n}\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the index is stale")
    args = parser.parse_args(argv)
    gates = _gates()
    target = ROOT / gates.LEAK_INDEX
    text = render(build_index(ROOT))
    if args.check:
        current = target.read_text(encoding="utf-8") if target.is_file() else ""
        ok = current == text
        print(f"leak-index: {'up to date' if ok else 'STALE, rerun the builder'}")
        return 0 if ok else 1
    target.write_bytes(text.encode("utf-8"))
    print(f"leak-index: {len(json.loads(text)['hashes'])} hashes -> {gates.LEAK_INDEX}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
