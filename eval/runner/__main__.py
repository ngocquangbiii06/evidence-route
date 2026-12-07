"""Module entrypoint for ``python -m eval.runner``."""

from __future__ import annotations

from eval.runner.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
