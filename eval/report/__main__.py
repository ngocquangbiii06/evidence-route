"""Module execution entrypoint for ``python -m eval.report``."""

from __future__ import annotations

from eval.report.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
