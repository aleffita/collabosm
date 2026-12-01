"""Subprocess entrypoint for google-colab-cli commands with cross-platform termios guard."""

from __future__ import annotations

import sys

from collabosm.colab.compat import ensure_termios_compat


def main(argv: list[str] | None = None) -> int:
    ensure_termios_compat()
    from colab_cli.cli import app

    args = sys.argv[1:] if argv is None else list(argv)
    sys.argv = ["colab", *args]
    res = app()
    return int(res) if isinstance(res, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
