"""Air-gapped receipt OCR contracts, pinned model spec, and polygon geometry (v3.4)."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Annotated, Literal, Protocol, get_args, runtime_checkable

from pydantic import AfterValidator, BeforeValidator, Field, StrictInt, model_validator

from evidence_route.contracts import ContractModel, EvidenceId, NonEmptyStr

ReceiptBackendMode = Literal["fixture_json", "local_ocr"]
VALID_RECEIPT_BACKEND_MODES: tuple[ReceiptBackendMode, ...] = get_args(ReceiptBackendMode)
OcrFieldName = Literal["total", "subtotal", "discount", "vat",
    "date", "payment_method", "seller_name", "tax_code"]  # fmt: skip
CANONICAL_OCR_FIELD_NAMES: tuple[OcrFieldName, ...] = get_args(OcrFieldName)
ENV_RECEIPT_BACKEND_MODE = "EVIDENCE_ROUTE_RECEIPT_BACKEND_MODE"
ENV_OCR_MODEL_DIR = "EVIDENCE_ROUTE_OCR_MODEL_DIR"
ENV_RECEIPT_IMAGES_DIR = "EVIDENCE_ROUTE_RECEIPT_IMAGES_DIR"
DEFAULT_OCR_MODEL_SUBDIR = "ppocr-v5-vi-onnx"
_Pt = tuple[StrictInt, StrictInt]
QuadPolygon = tuple[_Pt, _Pt, _Pt, _Pt]
_BBox = tuple[StrictInt, StrictInt, StrictInt, StrictInt]
_Dim = Annotated[StrictInt, Field(ge=16, le=4096)]
_HEX = "0123456789abcdef"


# fmt: off
class ReceiptOcrError(RuntimeError): ...
class ReceiptOcrIntegrityError(ReceiptOcrError): ...
class ReceiptOcrUnavailableError(ReceiptOcrError): ...
class ReceiptImageInputError(ReceiptOcrError): ...

def is_hex_digest(value: str, *, length: int = 64) -> bool:
    return isinstance(value, str) and 0 < length == len(value) and all(c in _HEX for c in value)
def is_safe_relpath(relpath: str) -> bool:
    ok = isinstance(relpath, str) and bool(relpath) and relpath.strip() == relpath
    bad = not ok or "\\" in relpath or ":" in relpath or relpath[0] == "/" or relpath[-1] == "/"
    return (not bad and all(ord(c) >= 32 for c in relpath)
        and all(p not in ("", ".", "..") for p in relpath.split("/")))
def _req_hex(v: str, n: int = 64) -> str:
    if not is_hex_digest(v, length=n):
        raise ValueError(f"Expected a {n}-char lowercase hex digest.")
    return v
def _req_num(v: object, lo: float, hi: float, open_lo: bool = False) -> float:
    x = float(v) if not isinstance(v, bool) and isinstance(v, int | float) else float("nan")
    if not math.isfinite(x) or x > hi or (x <= lo if open_lo else x < lo):
        raise ValueError(f"Expected finite number in [{lo}, {hi}].")
    return x

_Hex40 = Annotated[NonEmptyStr, AfterValidator(lambda v: _req_hex(v, 40))]
_Hex64 = Annotated[NonEmptyStr, AfterValidator(_req_hex)]
_UnitConf = Annotated[float, BeforeValidator(lambda v: _req_num(v, 0, 1)), Field(ge=0.0, le=1.0)]
_RowRatio = Annotated[float, BeforeValidator(lambda v: _req_num(v, 0.0, 1.5, True))]

def polygon_signed_area2(poly: QuadPolygon) -> int:
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, (*poly[1:], poly[0]), strict=True))

def is_valid_non_self_intersecting_quad(poly: QuadPolygon) -> bool:
    if len(poly) != 4 or len(set(poly)) != 4 or polygon_signed_area2(poly) == 0:
        return False
    p = poly
    for a, b, c, d in ((p[0], p[1], p[2], p[3]), (p[1], p[2], p[3], p[0])):
        o = [(b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) for q in (c, d)]
        o += [(d[0] - c[0]) * (q[1] - c[1]) - (d[1] - c[1]) * (q[0] - c[0]) for q in (a, b)]
        if (o[0] * o[1] < 0 and o[2] * o[3] < 0) or any(
            v == 0 and min(u[0], q[0]) <= r[0] <= max(u[0], q[0])
            and min(u[1], q[1]) <= r[1] <= max(u[1], q[1])
            for v, u, q, r in ((o[0], a, b, c), (o[1], a, b, d), (o[2], c, d, a), (o[3], c, d, b))
        ):
            return False
    return True

def polygon_to_clamped_bbox(poly: QuadPolygon, image_width: int, image_height: int) -> _BBox:
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return (max(0, min(image_width, min(xs))), max(0, min(image_height, min(ys))),
        max(0, min(image_width, max(xs))), max(0, min(image_height, max(ys))))
def boxes_overlap(a: _BBox, b: _BBox) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])
def polygons_intersect(poly_a: QuadPolygon, poly_b: QuadPolygon) -> bool:
    axes = [(u[1] - v[1], v[0] - u[0]) for p in (poly_a, poly_b)
            for u, v in zip(p, (*p[1:], p[0]), strict=True) if u != v]
    for nx, ny in axes:
        pa = [q[0] * nx + q[1] * ny for q in poly_a]
        pb = [q[0] * nx + q[1] * ny for q in poly_b]
        if max(pa) < min(pb) or max(pb) < min(pa):
            return False
    return bool(axes)
def compute_bbox_iou(a: _BBox, b: _BBox) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter)
    return float(inter / union) if inter > 0 and union > 0 else 0.0

def _val_quad_bbox(poly: QuadPolygon, bbox: _BBox, bounds: tuple[int, int] | None = None) -> None:
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    if not is_valid_non_self_intersecting_quad(poly) or min(xs) < 0 or min(ys) < 0:
        raise ValueError("polygon must be a non-self-intersecting non-negative quad.")
    if bounds and (max(xs) > bounds[0] or max(ys) > bounds[1]):
        raise ValueError("polygon coordinates exceed image dimensions.")
    exp = polygon_to_clamped_bbox(poly, *bounds) if bounds else (min(xs), min(ys), max(xs), max(ys))
    if bbox != exp or bbox[0] >= bbox[2] or bbox[1] >= bbox[3] or polygon_signed_area2(poly) <= 0:
        raise ValueError("bbox must match polygon bounds and have positive area.")

class OcrEngineFingerprint(ContractModel):
    engine_family: NonEmptyStr = "ppocr_v5_det_asternet_vi_rec_onnx"
    source_revision: _Hex40
    det_relpath: NonEmptyStr
    det_sha256: _Hex64
    rec_relpath: NonEmptyStr
    rec_sha256: _Hex64
    charset_relpath: NonEmptyStr
    charset_sha256: _Hex64
    rec_input_height: StrictInt = Field(default=32, ge=16, le=128)
    det_limit_side_len: StrictInt = Field(default=960, ge=320, le=1920)
    det_limit_type: Literal["max", "min"] = "max"

    @model_validator(mode="after")
    def _val_rels(self) -> OcrEngineFingerprint:
        rels = (self.det_relpath, self.rec_relpath, self.charset_relpath)
        if not all(is_safe_relpath(p) for p in rels) or len(set(rels)) != 3:
            raise ValueError("Artifact relpaths must be three distinct safe relative paths.")
        return self
    @property
    def fingerprint_id(self) -> str:
        raw = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

class PinnedOcrModelSpec(ContractModel):
    det_url: NonEmptyStr
    rec_url: NonEmptyStr
    charset_url: NonEmptyStr
    fingerprint: OcrEngineFingerprint

    @model_validator(mode="after")
    def _val_urls(self) -> PinnedOcrModelSpec:
        urls = (self.det_url, self.rec_url, self.charset_url)
        if any(u[:8] != "https://" or len(u) <= 8 or any(c.isspace() for c in u) for u in urls):
            raise ValueError("Pinned OCR artifact URLs must be valid HTTPS URLs.")
        return self

_DET_U = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/det"
_REC_R = "aec29ab0aaf26061e861cb4b3a301988744c5fa3"
_REC_U = f"https://huggingface.co/asterxlabs/asternet-vietnamese-ocr/resolve/{_REC_R}"
DEFAULT_PINNED_PPOCR_V5_MODEL = PinnedOcrModelSpec(
    det_url=f"{_DET_U}/ch_PP-OCRv5_det_mobile.onnx", rec_url=f"{_REC_U}/asternet.onnx",
    charset_url=f"{_REC_U}/vocab.json", fingerprint=OcrEngineFingerprint(
        source_revision=_REC_R, det_relpath="PP-OCRv5_mobile_det_infer.onnx",
        det_sha256="4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
        rec_relpath="asternet.onnx", charset_relpath="vocab.json",
        rec_sha256="10c96b533e1f64031d73edfddafd7d4b13595544f11891f0531bcd72cb29be80",
        charset_sha256="82c6df018ceca8c10876947e0f7df798ed321825276ed7f3bb12ae3ed6dc647b",
    ),
)
DEFAULT_PINNED_OCR_MODEL = DEFAULT_PINNED_PPOCR_V5_MODEL

class _OcrBox(ContractModel):
    text: NonEmptyStr
    bbox: _BBox
    polygon: QuadPolygon
    confidence: _UnitConf

    @model_validator(mode="after")
    def _val_geom(self) -> _OcrBox:
        _val_quad_bbox(self.polygon, self.bbox)
        return self
    def __repr__(self) -> str:
        w = f", words={len(self.words)}" if isinstance(self, OcrLineObservation) else ""
        return f"{type(self).__name__}(bbox={self.bbox}, c={self.confidence:.3f}{w}, redacted=True)"
    __str__ = __repr__

class OcrWordBox(_OcrBox): ...
class OcrLineObservation(_OcrBox):
    words: tuple[OcrWordBox, ...] = ()

class _ImageBoundModel(ContractModel):
    image_sha256: _Hex64
    image_width: _Dim
    image_height: _Dim
    ocr_fingerprint_id: _Hex64

class OcrPageTranscript(_ImageBoundModel):
    page: Literal[1] = 1
    lines: tuple[OcrLineObservation, ...] = ()

    @model_validator(mode="after")
    def _val_bounds(self) -> OcrPageTranscript:
        if any(b[2] > self.image_width or b[3] > self.image_height
            for ln in self.lines for b in (ln.bbox, *(w.bbox for w in ln.words))):
            raise ValueError("OCR bbox exceeds page dimensions.")
        return self
    def __repr__(self) -> str:
        h, w, ht, n = self.image_sha256[:12], self.image_width, self.image_height, len(self.lines)
        return f"OcrPageTranscript(sha={h!r}, size=({w},{ht}), lines={n}, redacted=True)"
    __str__ = __repr__

class ReceiptFieldRegion(_ImageBoundModel):
    receipt_id: NonEmptyStr
    field_name: OcrFieldName
    evidence_id: EvidenceId
    page: Literal[1] = 1
    bbox: _BBox
    polygon: QuadPolygon
    confidence: _UnitConf

    @model_validator(mode="after")
    def _val_region(self) -> ReceiptFieldRegion:
        rid = self.receipt_id
        if (len(rid) != 5 or rid[0] != "r" or not all("0" <= c <= "9" for c in rid[1:])
            or self.evidence_id != f"EV_REC_{rid}_{self.field_name}"):
            raise ValueError("Invalid receipt_id or EV_REC_<receipt_id>_<field_name> binding.")
        _val_quad_bbox(self.polygon, self.bbox, (self.image_width, self.image_height))
        return self

class ReceiptImageMeta(_ImageBoundModel):
    page_count: Literal[1] = 1

class ReceiptOcrConfig(ContractModel):
    backend_mode: ReceiptBackendMode = "fixture_json"
    min_numeric_confidence: _UnitConf = 0.85
    min_text_confidence: _UnitConf = 0.70
    crop_padding_px: StrictInt = Field(default=2, ge=0, le=32)
    max_image_bytes: StrictInt = Field(default=10 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)
    max_image_pixels: StrictInt = Field(default=16_777_216, ge=256, le=64_000_000)
    row_merge_y_ratio: _RowRatio = 0.55

class PrecomputedOcrFixtureMeta(ContractModel):
    schema_version: Literal["v3.4"] = "v3.4"
    fingerprint: OcrEngineFingerprint
    image_count: StrictInt = Field(ge=1)
    transcripts_jsonl_sha256: _Hex64
    image_hashes_sha256: _Hex64
    manifest_sha256: _Hex64 | None = None

@runtime_checkable
class ReceiptOcrEngine(Protocol):
    @property
    def fingerprint(self) -> OcrEngineFingerprint: ...
    def recognize_image(self, image_bytes: bytes, *,
        receipt_id: str | None = None) -> OcrPageTranscript: ...

_PB_SUB: dict[str, dict[int, str]] = {
    "m": {7: "g", 20: "r", 25: "f"}, "r": {1: "g", 2: "g"}, "f": {7: "n", 11: "a"},
    "g": {1: "n", 5: "t", 15: "s"}, "n": {5: "a"}, "s": {1: "t", 2: "t"},
    "a": {5: "t", 6: "g", 10: "t", 11: "g", 22: "s", 23: "s"}}
def _pb_req(ok: bool, code: str) -> None:
    if not ok:
        raise ReceiptOcrIntegrityError(code)
def _pb_vi(buf: bytes, pos: int, end: int, code: str) -> tuple[int, int]:
    val = sh = 0
    while pos < end and sh < 64:
        b, pos, val = buf[pos], pos + 1, val | ((buf[pos] & 0x7F) << sh)
        if b < 0x80 and (sh < 63 or b <= 1):
            return val, pos
        sh += 7
    raise ReceiptOcrIntegrityError(code)
def verify_onnx_proto(buf: bytes, tag: str) -> bytes:
    bad, ext, st = f"ocr_proto:{tag}", f"ocr_external_shard:{tag}", [("m", 0, len(buf))]
    _pb_req(bool(buf), bad)
    while st:
        kind, pos, end = st.pop()
        while pos < end:
            hd, pos = _pb_vi(buf, pos, end, bad)
            _pb_req((fn := hd >> 3) > 0 and (wt := hd & 7) in (0, 1, 2, 5), bad)
            v, pos = _pb_vi(buf, pos, end, bad) if wt in (0, 2) else (4 + 4 * (wt == 1), pos)
            a, pos = (v, pos) if wt == 0 else (pos, pos + v)
            _pb_req((not (nk := _PB_SUB.get(kind, {}).get(fn)) or wt == 2) and pos <= end, bad)
            _pb_req(kind != "t" or (fn != 13 and (fn != 14 or (wt == 0 and a == 0))), ext)
            if nk:
                st.append((nk, a, pos))
    return buf
def parse_ocr_charset(raw: bytes) -> tuple[str, ...]:
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ReceiptOcrIntegrityError("ocr_charset_invalid") from exc
    chars = obj.get("chars") if isinstance(obj, dict) else None
    if not (isinstance(chars, list) and len(chars) >= 64 and chars[0] == "<blank>"
            and all(isinstance(x, str) for x in chars)):
        raise ReceiptOcrIntegrityError("ocr_charset_invalid")
    return tuple(chars)
# fmt: on
