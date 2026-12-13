"""Evaluate local receipt OCR. Pass --dataset for optional rendered replay."""

import argparse
import json
import re
import sys
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Never

from evidence_route.contracts import ToolResult
from evidence_route.receipt.ocr_contracts import ReceiptFieldRegion, ReceiptOcrEngine
from evidence_route.receipt.ocr_engine import OnnxPpOcrEngine, PrecomputedOcrEngine
from evidence_route.receipt.ocr_pipeline import LocalOcrReceiptBackend
from evidence_route.receipt.verify import verify_and_build_receipt_result

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import build_receipt_ocr_fixtures as fixtures
from scripts import v34_ocr_metrics as metrics
from scripts.render_v34_receipt_benchmark import render_receipt_payload_to_png

_SIZES = dict(clean_printed=8, optical_degraded=6, anomaly_review=6, adversarial_injection=4)
_RECEIPTS = fixtures.REPO_ROOT / "data/receipts"
type Report = dict[str, Any]


class EvalCompletenessError(ValueError):
    code = "incomplete_eval"


class AggregateOnlyError(ValueError):
    pass


def _require(ok: bool) -> None:
    if not ok:
        raise EvalCompletenessError(EvalCompletenessError.code)


def _coverage(expected: set[str], processed: set[str]) -> Report:
    return dict(
        expected_unique_ids=len(expected),
        processed_unique_ids=len(processed),
        ids_match=expected == processed,
    )


def _verify_group(group: Report, size: int | None = None) -> None:
    expected = group["expected_unique_ids"]
    _require(group["ids_match"] and expected == group["processed_unique_ids"] > 0)
    if size is not None:
        _require(expected == size == group["case_count"])
    _require(group["backend_error_count"] == group["raw_ocr_leak_count"] == 0)
    _require(group["unexpected_region_count"] == 0 and not group.get("unexpected_region_fields"))


def verify_eval_completeness(report: Report, *, check_thresholds: bool = False) -> None:
    try:
        if "dataset" in report:
            verify_eval_completeness(report["dataset"])
        if "mode" in report:
            for name in _modes(report["mode"]):
                run = report[name]
                for cohort, size in _SIZES.items():
                    _verify_group(run[cohort], size)
                if check_thresholds:
                    clean, adv = run["clean_degraded"], run["adversarial_injection"]
                    _require(clean["field_exact_match_rate"] >= 0.95)
                    _require(clean["bbox_hit_at_50_rate"] >= 0.90)
                    _require(clean["false_review_rate"] <= 0.10)
                    _require(run["anomaly_review"]["review_recall"] == 1)
                    _require(adv["status_match_rate"] == adv["taint_detection_recall"] == 1)
        else:
            _verify_group(report["receipts"])
            cases = report["cases"]
            _require(
                cases["ids_match"]
                and cases["expected_unique_ids"] == cases["processed_unique_ids"] > 0
            )
    except (KeyError, TypeError) as exc:
        raise EvalCompletenessError(EvalCompletenessError.code) from exc


def _modes(mode: str) -> tuple[str, ...]:
    _require(mode in ("precomputed", "onnx", "both"))
    return ("precomputed", "onnx") if mode == "both" else (mode,)


def _init_onnx(model_dir: Path | None) -> tuple[ReceiptOcrEngine, float]:
    start = perf_counter()
    engine = OnnxPpOcrEngine.from_local_dir(model_dir)
    return engine, (perf_counter() - start) * 1000


def run_v34_benchmark_eval(
    mode: str = "precomputed",
    *,
    manifest: Path = fixtures.DEFAULT_MANIFEST,
    images_dir: Path = fixtures.DEFAULT_FIXTURE_DIR / "images",
    precomputed_jsonl: Path = fixtures.DEFAULT_JSONL,
    precomputed_meta: Path = fixtures.DEFAULT_META,
    model_dir: Path | None = None,
    onnx_engine: ReceiptOcrEngine | None = None,
) -> Report:
    cases = metrics.load_receipt_ocr_cases(manifest)
    report: Report = dict(mode=mode, cold_ort_session_init_ms=None, precomputed_lookup_ms=None)
    report.update(warm_onnx_p50_ms=None, warm_onnx_p95_ms=None)
    for name in _modes(mode):
        if name == "onnx":
            if onnx_engine is None:
                engine, report["cold_ort_session_init_ms"] = _init_onnx(model_dir)
            else:
                engine = onnx_engine
        else:
            engine = PrecomputedOcrEngine.from_files(precomputed_jsonl, precomputed_meta)
        backend = LocalOcrReceiptBackend(
            images_root=images_dir, ocr_engine=engine, allowed_ids=[c.receipt_id for c in cases]
        )
        if name == "onnx":
            backend.get_receipt(cases[0].receipt_id, run_id="warmup")
        scores, times = [], []
        for case in cases:
            raw = backend.resolve_verified_image_bytes(case.receipt_id)
            _require(sha256(raw).hexdigest() == case.image_sha256)
            start = perf_counter()
            result = backend.get_receipt(case.receipt_id, run_id="benchmark", staged_entry=raw)
            times.append((perf_counter() - start) * 1000)
            scores.append(metrics.score_receipt_ocr_case(case, result))
        p50, p95 = median(times), sorted(times)[ceil(0.95 * len(times)) - 1]
        if name == "onnx":
            report.update(warm_onnx_p50_ms=p50, warm_onnx_p95_ms=p95)
        else:
            report[name + "_lookup_ms"] = dict(p50=p50, p95=p95)
        summaries = metrics.aggregate_receipt_ocr_metrics(scores)
        groups: Report = {}
        for cohort, summary in summaries.items():
            rows = [s for s in scores if s.cohort == cohort]
            coverage = _coverage(
                {c.receipt_id for c in cases if c.cohort == cohort},
                {s.receipt_id for s in rows if s.actual_status in ("ok", "review")},
            )
            groups[cohort] = dict(
                **summary.model_dump(),
                **coverage,
                unexpected_region_count=sum(len(s.unexpected_region_fields) for s in rows),
            )
        clean = [
            s.model_copy(update={"cohort": "clean_printed"})
            for s in scores
            if s.cohort in ("clean_printed", "optical_degraded")
        ]
        combined = metrics.aggregate_receipt_ocr_metrics(clean)
        groups["clean_degraded"] = combined["clean_printed"].model_dump()
        report[name] = groups
    return report


def _values(result: ToolResult, rid: str) -> Report:
    prefix = f"EV_REC_{rid}_"
    return {
        e.evidence_id: e.value
        for e in result.evidence
        if e.value is not None and e.evidence_id.startswith(prefix)
    }


def _unexpected_regions(regions: object, allowed: set[str]) -> int:
    if not isinstance(regions, dict):
        return 1
    count = 0
    for key, value in regions.items():
        try:
            region = ReceiptFieldRegion.model_validate(value)
        except ValueError:
            count += 1
        else:
            count += int(region.evidence_id != key or key not in allowed)
    return count


def _compare(root: Path, receipts: Path, rid: str, backend: LocalOcrReceiptBackend) -> Report:
    _require(re.fullmatch(r"r[0-9]{4}", rid) is not None)
    fixture = json.loads((receipts / f"{rid}.json").read_bytes())
    payload = fixture["receipt"]
    truth = verify_and_build_receipt_result(
        rid, payload, run_id="dev", ocr_text=fixture.get("ocr_text")
    )
    png, boxes = render_receipt_payload_to_png(payload)
    (root / f"{rid}.png").write_bytes(png)
    result = backend.get_receipt(rid, run_id="dev")
    fields = _values(result, rid)
    regions = result.data.get("field_regions", {})
    allowed = fields.keys() & {f"EV_REC_{rid}_{k}" for k in boxes}
    leak = re.search(r'"(?:ocr_text|raw_ocr|ocr_lines|transcript)"\s*:', result.model_dump_json())
    taint = "untrusted_taint_detected"
    return dict(
        backend_error_count=int(
            result.status not in ("ok", "review") or "RECEIPT_OCR_BACKEND_ERROR" in result.warnings
        ),
        raw_ocr_leak_count=int(bool(leak) or any(e.quote is not None for e in result.evidence)),
        unexpected_region_count=_unexpected_regions(regions, allowed),
        status_matches=result.status == truth.status,
        taint_matches=bool(result.data.get(taint)) == bool(truth.data.get(taint)),
        fields_match=fields == _values(truth, rid),
    )


def _locked(value: str) -> bool:
    folded = value.casefold()
    return any(token in folded for token in ("check", "private", "test_v3"))


def _is_locked_dataset_path(dataset: Path) -> bool:
    resolved = dataset.resolve()
    root = fixtures.REPO_ROOT.resolve()
    return (
        _locked(dataset.name)
        or _locked(resolved.name)
        or (resolved.is_relative_to(root) and _locked(str(resolved.relative_to(root))))
        or (not dataset.is_absolute() and _locked(str(dataset)))
    )


def _load_rows(dataset: Path, aggregate_only: bool) -> list[Report]:
    if not aggregate_only and _is_locked_dataset_path(dataset):
        raise AggregateOnlyError
    rows = [json.loads(line) for line in dataset.read_bytes().splitlines() if line.strip()]
    if not aggregate_only and any(_locked(str(row.get("split", ""))) for row in rows):
        raise AggregateOnlyError
    return rows


def run_dev_rendered_replay_eval(
    dataset: Path = fixtures.REPO_ROOT / "eval/datasets/dev.jsonl",
    *,
    receipts_dir: Path = _RECEIPTS,
    engine: ReceiptOcrEngine,
    aggregate_only: bool = False,
) -> Report:
    rows = _load_rows(dataset, aggregate_only)
    cases = {}
    for row in rows:
        if ids := row.get("attached_receipt_ids"):
            _require(row["case_id"] not in cases and isinstance(ids, list))
            cases[row["case_id"]] = set(ids)
    expected = {rid for ids in cases.values() for rid in ids}
    with TemporaryDirectory() as folder:
        root = Path(folder)
        backend = LocalOcrReceiptBackend(images_root=root, allowed_ids=expected, ocr_engine=engine)
        results = {rid: _compare(root, receipts_dir, rid, backend) for rid in sorted(expected)}
    done = {rid for rid, r in results.items() if not r["backend_error_count"]}
    complete = {cid for cid, ids in cases.items() if ids <= done}
    totals = {k: sum(r[k] for r in results.values()) for k in next(iter(results.values()), {})}
    report = dict(
        cases=_coverage(set(cases), complete), receipts=_coverage(expected, done) | totals
    )
    if not aggregate_only:
        report["details"] = results
    return report


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise ValueError


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = _Parser(description=__doc__)
    p.add_argument("--mode", choices=("precomputed", "onnx", "both"), default="precomputed")
    for name, default in {
        "manifest": fixtures.DEFAULT_MANIFEST,
        "images-dir": fixtures.DEFAULT_FIXTURE_DIR / "images",
        "precomputed-jsonl": fixtures.DEFAULT_JSONL,
        "precomputed-meta": fixtures.DEFAULT_META,
        "model-dir": None,
        "dataset": None,
        "receipts-dir": _RECEIPTS,
        "output-json": None,
        "output-md": None,
    }.items():
        p.add_argument("--" + name, type=Path, default=default)
    for flag in ("--skip-dataset", "--require-complete", "--aggregate-only"):
        p.add_argument(flag, action="store_true")
    return p.parse_args(argv)


def _run_eval(a: argparse.Namespace) -> Report:
    path: Path | None = None if a.skip_dataset else a.dataset
    if path is not None and not a.aggregate_only:
        _load_rows(path, False)
    engine = cold_ms = None
    if path is not None and a.mode in ("onnx", "both"):
        engine, cold_ms = _init_onnx(a.model_dir)
    report = run_v34_benchmark_eval(
        a.mode,
        manifest=a.manifest,
        images_dir=a.images_dir,
        precomputed_jsonl=a.precomputed_jsonl,
        precomputed_meta=a.precomputed_meta,
        model_dir=a.model_dir,
        onnx_engine=engine,
    )
    if cold_ms is not None:
        report["cold_ort_session_init_ms"] = cold_ms
    verify_eval_completeness(report, check_thresholds=a.require_complete)
    if path is not None:
        if engine is None:
            engine = PrecomputedOcrEngine.from_files(a.precomputed_jsonl, a.precomputed_meta)
        dataset = run_dev_rendered_replay_eval(
            path,
            receipts_dir=a.receipts_dir,
            engine=engine,
            aggregate_only=a.aggregate_only,
        )
        verify_eval_completeness(dataset)
        report = {**report, "dataset": dataset}
    return report


def main(argv: list[str] | None = None) -> int:
    try:
        a = _parse(argv)
        report = _run_eval(a)
        body = json.dumps(report, indent=2) + "\n"
        if a.output_json:
            a.output_json.write_text(body, encoding="utf-8")
        if a.output_md:
            a.output_md.write_text("# Receipt OCR\n\n```json\n" + body + "```\n", encoding="utf-8")
        if not (a.output_json or a.output_md):
            print(body, end="")
        return 0
    except EvalCompletenessError:
        code = EvalCompletenessError.code
    except AggregateOnlyError:
        print("op=v34_ocr_eval code=aggregate_only_required", file=sys.stderr)
        return 2
    except OSError:
        code = "io_error"
    except Exception:
        code = "eval_failed"
    print(f"op=v34_ocr_eval code={code}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
