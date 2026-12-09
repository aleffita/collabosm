"""Subprocess entrypoint for google-colab-cli commands with cross-platform termios guard."""

from __future__ import annotations

import sys

from collabosm.colab.compat import ensure_termios_compat


def main(argv: list[str] | None = None) -> int:
    ensure_termios_compat()
    from colab_cli.cli import app

    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == ["ssh"] and "--proxy-mode" in args:
        from colab_cli.common import state

        def no_allocation(*_args, **_kwargs):
            raise RuntimeError("SSH reconnect cannot create or allocate a Colab VM")

        state.client.assign = no_allocation
    sys.argv = ["colab", *args]
    res = app()
    return int(res) if isinstance(res, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
