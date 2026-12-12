"""Serve only the masked pixels of verified receipt evidence."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Response

from evidence_route.api.schemas import EvidenceRegionResponse
from evidence_route.api.trace_store import TraceStore
from evidence_route.receipt import (
    LocalOcrReceiptBackend,
    ReceiptOcrConfig,
    render_masked_evidence_crop,
    resolve_receipt_runtime_config,
)


def _render_crop(
    region: EvidenceRegionResponse, images_dir: Path | None, config: ReceiptOcrConfig | None
) -> bytes:
    try:
        mode, root = resolve_receipt_runtime_config(
            receipt_backend_mode=config.backend_mode if config else None,
            receipt_images_dir=images_dir,
        )
        if mode != "local_ocr" or root is None:
            raise ValueError("Receipt images unavailable.")
        backend = LocalOcrReceiptBackend(
            images_root=root, allowed_ids=(region.receipt_id,), config=config
        )
        image = backend.resolve_verified_image_bytes(region.receipt_id)
        return render_masked_evidence_crop(image, region, config=config)
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(409, "Receipt image unavailable or changed.") from None


def register_evidence_crop_routes(
    app: FastAPI,
    store: TraceStore,
    receipt_images_dir: Path | None = None,
    receipt_ocr_config: ReceiptOcrConfig | None = None,
) -> None:
    @app.get(
        "/v1/traces/{trace_id}/evidence/{evidence_id}/crop",
        response_class=Response,
        responses={200: {"content": {"image/png": {}}}},
    )
    def get_evidence_crop(trace_id: str, evidence_id: str) -> Response:
        trace = store.get(trace_id)
        if trace is None:
            raise HTTPException(404, "Trace not found.")
        if trace.response.status != "answered":
            raise HTTPException(409, "Trace has no released answer.")
        region = trace.verified_regions().get(evidence_id)
        if region is None:
            raise HTTPException(404, "Evidence region not found.")
        return Response(
            content=_render_crop(region, receipt_images_dir, receipt_ocr_config),
            media_type="image/png",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )
