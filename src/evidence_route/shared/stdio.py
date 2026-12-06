"""UTF-8 stdio reconfiguration helper for Windows PowerShell safety."""

from __future__ import annotations

import sys


def configure_utf8_stdio(*, errors: str | None = "replace") -> None:
    """Reconfigure stdout and stderr to UTF-8 when the stream supports it."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            if errors is None:
                reconfigure(encoding="utf-8")
            else:
                reconfigure(encoding="utf-8", errors=errors)
        except OSError:
            continue
