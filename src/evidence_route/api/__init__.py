"""EvidenceRoute HTTP API package."""

from __future__ import annotations

from evidence_route.api.app import create_app as create_app
from evidence_route.api.app import main as main

__all__ = ["create_app", "main"]
