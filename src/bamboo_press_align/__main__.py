"""Module entrypoint supporting `python3 -m bamboo_press_align <subcommand>`."""

from __future__ import annotations

import json
import sys
from typing import Sequence

from bamboo_press_align.cli import main


def run_module_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the bamboo_press_align CLI and translate top-level errors cleanly."""
    try:
        return main(argv)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # pragma: no cover
        error_payload = {
            "error": str(exc),
            "error_type": type(exc).__name__,
        }
        sys.stderr.write(json.dumps(error_payload, sort_keys=True) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(run_module_cli())
