"""Module entrypoint for ``python -m eval.taxonomy``."""

from __future__ import annotations

from eval.taxonomy.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
