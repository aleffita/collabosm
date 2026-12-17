"""Local client identity, independent of all VM and controller state."""

from __future__ import annotations

import contextlib
import os
import secrets
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path


def local_key_path() -> Path:
    """Stable per OS user, also when --state-dir or COLLABOSM_STATE_DIR changes."""
    return Path.home() / ".config" / "collabosm" / "local-key"


def _read(path: Path, *, private: bool) -> str:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or (os.name == "posix" and info.st_uid != os.getuid()):
        raise ValueError("Local key must be a regular file owned by this user")
    if private and os.name == "posix" and info.st_mode & 0o077:
        path.chmod(0o600)
    value = path.read_text(encoding="utf-8").strip()
    if not value or not value.isascii() or not value.isprintable() or " " in value:
        raise ValueError("Local key file is invalid. Restore its original contents before starting.")
    return value


def local_identity(state_dir: Path, *, key_file: Path | None = None, create: bool = True) -> str:
    """Import the active legacy key once, then keep the winner across concurrent starts."""
    dest = key_file or local_key_path()
    try:
        return _read(dest, private=True)
    except FileNotFoundError:
        pass
    try:
        value = _read(state_dir / "local-key", private=False)
    except FileNotFoundError:
        if not create:
            raise FileNotFoundError("Start the local controller once to initialize its key") from None
        value = "sk-local-" + secrets.token_hex(32)
    dest.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    # Link only a fully written file. Parallel starts never replace an existing identity.
    fd, raw = tempfile.mkstemp(dir=dest.parent, prefix=".key-init-")
    tmp = Path(raw)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(value + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        with contextlib.suppress(FileExistsError):
            os.link(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return _read(dest, private=True)


def copy_local_key(key: str) -> None:
    """Copy only on explicit user action. Never pass a bearer on the command line."""
    executable = shutil.which("clip.exe") or shutil.which("wl-copy") or shutil.which("pbcopy")
    if executable is None:
        raise RuntimeError("No clipboard helper found. Use the local access panel to copy the key.")
    subprocess.run([executable], input=key.encode("ascii"), timeout=8, check=True)
