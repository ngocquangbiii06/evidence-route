"""Build, bootstrap, and deterministically verify v3.5 legal E5 vector snapshots."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from evidence_route import legal as _leg
from evidence_route.contracts import LegalPassage, SpecialistAgentName
from evidence_route.orchestrator.single_agent_tools import (
    _build_flat_offline_calls,
    _valid_attached_receipt_ids,
)
from evidence_route.planning.decomposer import Decomposer
from evidence_route.planning.premises import extract_premises
from evidence_route.routing import sanitize_untrusted_query

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RETRIEVAL_FIXTURE_PATH = REPO_ROOT / "tests/fixtures/legal_retrieval_v35.jsonl"
DEFAULT_GOLDEN_DEV_PATH = REPO_ROOT / "tests/golden/dev.json"
DEFAULT_DEMO_PRESETS_PATH = REPO_ROOT / "configs/demo_presets.json"
DEFAULT_QUERY_VECTORS_PATH = REPO_ROOT / "tests/fixtures/legal_test_query_vectors.npz"
DEFAULT_QUERY_VECTORS_META_PATH = DEFAULT_QUERY_VECTORS_PATH.with_suffix(".meta.json")
_LEGAL_CHUNKS_PATH = _leg.DEFAULT_LEGAL_CHUNKS_PATH
_LEGAL_VECTORS_PATH = _leg.DEFAULT_LEGAL_VECTORS_PATH
_LEGAL_VECTORS_META_PATH = _leg.DEFAULT_LEGAL_VECTORS_META_PATH
_PINNED_MODEL = _leg.DEFAULT_PINNED_E5_MODEL
_PRESET_AGENTS: tuple[tuple[SpecialistAgentName, ...], ...] = (
    ("legal",),
    ("receipt", "legal", "bi"),
)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _new_tmp(dest: Path) -> tuple[Any, Path]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode="wb", dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp", delete=False
    )
    return tmp, Path(tmp.name)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    raw = f"{json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)}\n".encode()
    tmp, tmp_path = _new_tmp(path)
    try:
        with tmp:
            tmp.write(raw)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_passages(chunks_path: Path) -> tuple[list[LegalPassage], str]:
    raw = chunks_path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    items = payload["passages"] if isinstance(payload, dict) else payload
    if not isinstance(items, list) or not items:
        raise _leg.LegalVectorIntegrityError(f"Expected non-empty passages list in {chunks_path}.")
    return [LegalPassage.model_validate(item) for item in items], hashlib.sha256(raw).hexdigest()


def _download_verified(client: httpx.Client, url: str, dest: Path, expected_sha: str) -> None:
    tmp, tmp_path = _new_tmp(dest)
    try:
        hasher = hashlib.sha256()
        with tmp, client.stream("GET", url) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_bytes(chunk_size=65536):
                if chunk:
                    hasher.update(chunk)
                    tmp.write(chunk)
        if (digest := hasher.hexdigest()) != expected_sha:
            raise _leg.LegalVectorIntegrityError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha}, got {digest}."
            )
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def bootstrap_model(
    model_dir: Path | None = None, *, spec: _leg.PinnedModelSpec = _PINNED_MODEL
) -> Path:
    """Ensure pinned ONNX E5 artifacts exist locally with verified SHA-256 digests."""
    target = Path(model_dir) if model_dir is not None else _leg.resolve_default_embed_model_dir()
    target.mkdir(parents=True, exist_ok=True)
    root_res, fp = target.resolve(), spec.fingerprint
    artifacts = [
        (fp.onnx_relpath, fp.onnx_sha256), *fp.external_shards,
        (fp.tokenizer_relpath, fp.tokenizer_sha256),
    ]  # fmt: skip
    pending: list[tuple[str, Path, str]] = []
    for rel, sha in artifacts:
        if not (dest := target / rel).resolve().is_relative_to(root_res):
            raise _leg.LegalVectorIntegrityError(f"Artifact escapes model dir: {rel!r}.")
        if not (dest.is_file() and _sha256_file(dest) == sha):
            pending.append((rel, dest, sha))
    if pending:
        base_url = f"{spec.repo_url.rstrip('/')}/resolve/{fp.model_revision}"
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            for rel, dest, sha in pending:
                _download_verified(client, f"{base_url}/{rel}", dest, sha)
    manifest = {
        "model_id": fp.model_id, "model_revision": fp.model_revision, "repo_url": spec.repo_url,
        "onnx_relpath": fp.onnx_relpath, "onnx_sha256": fp.onnx_sha256,
        "external_shards": [[r, s] for r, s in fp.external_shards],
        "tokenizer_relpath": fp.tokenizer_relpath, "tokenizer_sha256": fp.tokenizer_sha256,
        "sizes": {rel: (target / rel).stat().st_size for rel, _ in artifacts},
    }  # fmt: skip
    _write_json_atomic(target / "model_manifest.json", manifest)
    return target


def build_vectors(
    *, chunks_path: Path = _LEGAL_CHUNKS_PATH, npz_path: Path = _LEGAL_VECTORS_PATH,
    meta_path: Path = _LEGAL_VECTORS_META_PATH, model_dir: Path | None = None,
) -> _leg.LegalVectorMeta:  # fmt: skip
    """Encode all legal passages with deterministic ONNX threads and write verified snapshots."""
    passages, corpus_sha = _load_passages(chunks_path)
    emb = _leg.OnnxMultilingualE5Embedder.from_local_dir(model_dir, deterministic_threads=True)
    idx = _leg.LegalVectorIndex.build_from_passages(
        passages, embedder=emb, corpus_sha256=corpus_sha
    )
    return idx.save_deterministic(npz_path, meta_path, corpus_sha256=corpus_sha)


def verify_rebuild(
    *, chunks_path: Path = _LEGAL_CHUNKS_PATH, npz_path: Path = _LEGAL_VECTORS_PATH,
    meta_path: Path = _LEGAL_VECTORS_META_PATH, model_dir: Path | None = None,
) -> None:  # fmt: skip
    """Assert bit-exact determinism across two independent ONNX runs and the committed snapshot."""
    passages, corpus_sha = _load_passages(chunks_path)
    runs = [
        _leg.LegalVectorIndex.build_from_passages(
            passages,
            corpus_sha256=corpus_sha,
            embedder=_leg.OnnxMultilingualE5Embedder.from_local_dir(
                model_dir, deterministic_threads=True
            ),
        )  # fmt: skip
        for _ in range(2)
    ]
    committed = _leg.LegalVectorIndex.load_verified(
        npz_path, meta_path, passages=passages,
        expected_corpus_sha256=corpus_sha, expected_fingerprint=_PINNED_MODEL.fingerprint,
    )  # fmt: skip
    h1, h2, hc = (
        runs[0].embeddings_npy_sha256, runs[1].embeddings_npy_sha256,
        committed.embeddings_npy_sha256,
    )  # fmt: skip
    if (
        not (h1 == h2 == hc)
        or runs[0].ev_rag_ids_sha256 != committed.ev_rag_ids_sha256
        or runs[0].embed_inputs_sha256 != committed.embed_inputs_sha256
    ):
        raise _leg.LegalVectorIntegrityError(f"Rebuild mismatch: {h1[:12]}/{h2[:12]}/{hc[:12]}.")


def _expected_query_hashes(
    fp: _leg.EmbedderFingerprint,
    *,
    retrieval_fixture_path: Path = DEFAULT_RETRIEVAL_FIXTURE_PATH,
    golden_dev_path: Path = DEFAULT_GOLDEN_DEV_PATH,
    presets_path: Path = DEFAULT_DEMO_PRESETS_PATH,
) -> dict[str, str]:
    by_hash: dict[str, str] = {}
    for q in _collect_fixture_queries(
        retrieval_fixture_path=retrieval_fixture_path,
        golden_dev_path=golden_dev_path,
        presets_path=presets_path,
    ):
        norm_q = _leg.normalize_query_for_embedding(q, prefix=fp.query_prefix)
        by_hash.setdefault(hashlib.sha256(norm_q.encode("utf-8")).hexdigest(), norm_q)
    return by_hash


def verify_committed(
    *, chunks_path: Path = _LEGAL_CHUNKS_PATH, npz_path: Path = _LEGAL_VECTORS_PATH,
    meta_path: Path = _LEGAL_VECTORS_META_PATH,
    query_npz_path: Path | None = DEFAULT_QUERY_VECTORS_PATH,
    query_meta_path: Path | None = DEFAULT_QUERY_VECTORS_META_PATH,
    retrieval_fixture_path: Path = DEFAULT_RETRIEVAL_FIXTURE_PATH,
    golden_dev_path: Path = DEFAULT_GOLDEN_DEV_PATH,
    presets_path: Path = DEFAULT_DEMO_PRESETS_PATH,
) -> None:  # fmt: skip
    """Verify committed legal and query vector snapshots without touching any local ONNX model."""
    passages, corpus_sha = _load_passages(chunks_path)
    fp = _PINNED_MODEL.fingerprint
    _leg.LegalVectorIndex.load_verified(
        npz_path, meta_path, passages=passages,
        expected_corpus_sha256=corpus_sha, expected_fingerprint=fp,
    )  # fmt: skip
    if query_npz_path is not None:
        q_meta = query_meta_path or query_npz_path.with_suffix(".meta.json")
        _leg.PrecomputedQueryEmbedder.from_files(query_npz_path, q_meta, expected_fingerprint=fp)
        expected = set(
            _expected_query_hashes(
                fp,
                retrieval_fixture_path=retrieval_fixture_path,
                golden_dev_path=golden_dev_path,
                presets_path=presets_path,
            )
        )
        with np.load(query_npz_path, allow_pickle=False) as arc:
            stored = {str(x) for x in np.asarray(arc["query_hashes"])}
        if not expected.issubset(stored):
            missing = sorted(expected - stored)
            raise _leg.LegalVectorIntegrityError(
                f"Query vector fixture missing {len(missing)} expected query hash(es): "
                f"{missing[0][:12]}."
            )
        if stored != expected:
            extra = sorted(stored - expected)
            raise _leg.LegalVectorIntegrityError(
                f"Query vector fixture has {len(extra)} stale query hash(es): {extra[0][:12]}."
            )


def _collect_golden_dev_queries(golden_dev_path: Path) -> list[str]:
    records = json.loads(golden_dev_path.read_text(encoding="utf-8")).get("records", {})
    queries: list[str] = []
    for arm in (a for a in records.values() if isinstance(a, dict)):
        for call in (c for rec in arm.values() for c in rec.get("dispatched_calls", [])):
            is_leg = call.get("tool") == "legal_lookup" or str(call.get("name", "")).endswith(
                "legal_lookup"
            )
            if is_leg and isinstance(q := (call.get("args") or {}).get("query"), str) and q.strip():
                queries.append(q)
    return queries


async def _collect_demo_preset_queries(presets_path: Path) -> list[str]:
    presets = json.loads(presets_path.read_text(encoding="utf-8"))
    dec, queries = Decomposer(llm_client=None), list[str]()
    for p in presets:
        q, att = str(p["query"]), list(p.get("attached_receipt_ids", ()))
        queries.extend(_leg.build_legal_subqueries(q))
        for agents in _PRESET_AGENTS:
            dr = await dec.decompose(q, agents, attached_receipt_ids=att)
            queries.extend(
                s.args["query"] for s in dr.plan.subtasks
                if s.tool == "legal_lookup" and isinstance(s.args.get("query"), str)
            )  # fmt: skip
        calls = _build_flat_offline_calls(
            sanitize_untrusted_query(q), extract_premises(q, attached_receipt_ids=att),
            _valid_attached_receipt_ids(att),
        )  # fmt: skip
        queries.extend(
            str(a["query"]) for _, t, a in calls
            if t == "legal_lookup" and isinstance(a.get("query"), str)
        )  # fmt: skip
    return queries


def _collect_fixture_queries(
    *, retrieval_fixture_path: Path = DEFAULT_RETRIEVAL_FIXTURE_PATH,
    golden_dev_path: Path = DEFAULT_GOLDEN_DEV_PATH,
    presets_path: Path = DEFAULT_DEMO_PRESETS_PATH,
) -> list[str]:  # fmt: skip
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.v35_retrieval_metrics import load_legal_retrieval_cases

    return [
        *(c.query for c in load_legal_retrieval_cases(retrieval_fixture_path)),
        *_collect_golden_dev_queries(golden_dev_path),
        *asyncio.run(_collect_demo_preset_queries(presets_path)),
    ]


def encode_query_fixture(
    *, npz_path: Path = DEFAULT_QUERY_VECTORS_PATH,
    meta_path: Path = DEFAULT_QUERY_VECTORS_META_PATH, model_dir: Path | None = None,
) -> _leg.QueryVectorFixtureMeta:  # fmt: skip
    """Encode all CI benchmark, golden dev, and demo preset legal queries deterministically."""
    emb = _leg.OnnxMultilingualE5Embedder.from_local_dir(model_dir, deterministic_threads=True)
    fp = emb.fingerprint
    by_hash = _expected_query_hashes(fp)
    hashes = sorted(by_hash)
    vecs = np.ascontiguousarray(emb.encode_queries([by_hash[h] for h in hashes]), np.dtype("<f4"))
    arc_sha = _leg.save_deterministic_npz(
        npz_path, {"query_hashes": np.asarray(hashes, dtype="<U64"), "embeddings": vecs}
    )
    meta = _leg.QueryVectorFixtureMeta(
        fingerprint=fp, query_count=len(hashes), query_hashes_sha256=_leg.hash_string_lines(hashes),
        embeddings_npy_sha256=_leg.hash_npy_array(vecs), archive_sha256=arc_sha,
    )  # fmt: skip
    _write_json_atomic(meta_path, meta.model_dump(mode="json"))
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for bootstrapping, building, and verifying v3.5 legal vectors."""
    parser = argparse.ArgumentParser(description=__doc__)
    flags = (
        "--bootstrap-model", "--build", "--encode-query-fixture",
        "--verify-rebuild", "--verify-committed",
    )  # fmt: skip
    for flag in flags:
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--model-dir", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not any(getattr(args, f.lstrip("-").replace("-", "_")) for f in flags):
        parser.error("Specify at least one action flag.")
    if args.bootstrap_model:
        print(f"bootstrap-model: verified {bootstrap_model(args.model_dir)}")
    if args.build:
        m = build_vectors(model_dir=args.model_dir)
        print(f"build: {m.passage_count} passages, archive={m.archive_sha256[:16]}")
    if args.encode_query_fixture:
        qm = encode_query_fixture(model_dir=args.model_dir)
        print(f"encode-query-fixture: {qm.query_count} queries, archive={qm.archive_sha256[:16]}")
    if args.verify_rebuild:
        verify_rebuild(model_dir=args.model_dir)
        print("verify-rebuild: OK (bit-exact across 2 independent ONNX runs)")
    if args.verify_committed:
        verify_committed()
        print("verify-committed: OK (model-free integrity verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
