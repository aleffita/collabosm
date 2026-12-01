"""Desktop shortcut generator pointing to the installed collabosm entrypoint."""

from __future__ import annotations

import json
import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from collabosm.config import ICONS_DIR

NAME = "collabosm"
MARKER = "shortcut.json"
BLURB = "collabosm: Colab GPU Control Plane"
VERSION = 4


def desktop_dir() -> Path:
    if os.name == "nt":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", "[Environment]::GetFolderPath('Desktop')"],
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout.strip()
            if out:
                return Path(out)
        except (OSError, subprocess.SubprocessError):
            pass
    elif sys.platform.startswith("linux") and shutil.which("xdg-user-dir"):
        try:
            out = subprocess.run(
                ["xdg-user-dir", "DESKTOP"], capture_output=True, text=True, timeout=10
            ).stdout.strip()
            if out:
                return Path(out)
        except (OSError, subprocess.SubprocessError):
            pass
    return Path.home() / "Desktop"


def _launcher_exe() -> str:
    """Resolve the installed `collabosm` script next to sys.executable, or fallback to sys.executable."""
    scripts_dir = Path(sys.executable).parent
    cand = scripts_dir / ("collabosm.exe" if os.name == "nt" else "collabosm")
    if cand.exists():
        return str(cand)
    return sys.executable


def _launcher_args() -> list[str]:
    exe = _launcher_exe()
    if Path(exe).stem.lower() == "collabosm":
        return ["serve"]
    return ["-m", "collabosm", "serve"]


def create_windows(desktop: Path) -> Path:
    path = desktop / f"{NAME}.lnk"
    py = Path(sys.executable)
    target = str(py.with_name("pythonw.exe") if py.with_name("pythonw.exe").exists() else py)
    env = dict(
        os.environ,
        CO_LNK=str(path),
        CO_PY=target,
        CO_ARGS="-m collabosm serve",
        CO_DIR=str(Path.home()),
        CO_ICON=f"{ICONS_DIR / 'collabosm.ico'},0",
        CO_DESC=BLURB,
    )
    script = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:CO_LNK); "
        "$s.TargetPath = $env:CO_PY; $s.Arguments = $env:CO_ARGS; "
        "$s.WorkingDirectory = $env:CO_DIR; $s.IconLocation = $env:CO_ICON; "
        "$s.Description = $env:CO_DESC; $s.WindowStyle = 7; $s.Save()"
    )
    p = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if p.returncode != 0 or not path.exists():
        raise RuntimeError(f"could not write {path}: {(p.stderr or p.stdout or 'no answer').strip()[:300]}")
    return path


def _icns(resources: Path) -> str | None:
    if not (shutil.which("sips") and shutil.which("iconutil")):
        return None
    src = ICONS_DIR / "collabosm-mac.png"
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / f"{NAME}.iconset"
        iconset.mkdir()
        for size in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                px = str(size * scale)
                fname = f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"
                subprocess.run(
                    ["sips", "-z", px, px, str(src), "--out", str(iconset / fname)],
                    capture_output=True,
                    check=True,
                )
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset), "-o", str(resources / f"{NAME}.icns")],
            capture_output=True,
            check=True,
        )
    return f"{NAME}.icns"


def create_macos(desktop: Path) -> Path:
    app = desktop / f"{NAME}.app"
    contents = app / "Contents"
    macos = contents / "MacOS"
    resources = contents / "Resources"
    macos.mkdir(parents=True, exist_ok=True)
    resources.mkdir(parents=True, exist_ok=True)
    log = Path.home() / ".collabosm" / "server.log"
    exe_file = macos / NAME
    cmd = " ".join(shlex.quote(x) for x in [_launcher_exe(), *_launcher_args()])
    exe_file.write_text(
        f'#!/bin/bash\nmkdir -p "$HOME/.collabosm"\nexec {cmd} >> {shlex.quote(str(log))} 2>&1\n',
        encoding="utf-8",
        newline="\n",
    )
    exe_file.chmod(0o755)
    info: dict[str, str] = {
        "CFBundleName": NAME,
        "CFBundleDisplayName": NAME,
        "CFBundleExecutable": NAME,
        "CFBundleIdentifier": "io.collabosm.launcher",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": "0.2.0",
        "LSMinimumSystemVersion": "10.13",
    }
    try:
        icon = _icns(resources)
    except (OSError, subprocess.SubprocessError):
        icon = None
    if icon:
        info["CFBundleIconFile"] = icon
    with (contents / "Info.plist").open("wb") as fh:
        plistlib.dump(info, fh)
    return app


def _exec_quote(arg: str) -> str:
    for ch in ("\\", '"', "`", "$"):
        arg = arg.replace(ch, "\\" + ch)
    return f'"{arg}"'


def create_linux(desktop: Path) -> Path:
    exec_cmd = " ".join(_exec_quote(x) for x in [_launcher_exe(), *_launcher_args()])
    entry = (
        f"[Desktop Entry]\nType=Application\nName={NAME}\nComment={BLURB}\n"
        f"Exec={exec_cmd}\nIcon={ICONS_DIR / 'collabosm.png'}\n"
        "Terminal=true\nCategories=Development;Network;\n"
    )
    apps = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / "applications"
    written: list[Path] = []
    for folder in (apps, desktop):
        if folder == desktop and not desktop.is_dir():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{NAME}.desktop"
        path.write_text(entry, encoding="utf-8", newline="\n")
        path.chmod(0o755)
        written.append(path)
    if len(written) > 1 and shutil.which("gio"):
        subprocess.run(["gio", "set", str(written[-1]), "metadata::trusted", "true"], capture_output=True)
    return written[-1]


def create(desktop: Path | None = None) -> Path:
    dest = Path(desktop) if desktop else desktop_dir()
    if os.name == "nt":
        return create_windows(dest)
    if sys.platform == "darwin":
        return create_macos(dest)
    return create_linux(dest)


def ensure_once(
    state_dir: Path, *, log: Callable[[str], None] = print, desktop: Path | None = None
) -> Path | None:
    marker = Path(state_dir) / MARKER
    old = None
    if marker.exists():
        try:
            old = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
        if not isinstance(old, dict) or old.get("v", 1) >= VERSION:
            return None
    if old is not None and not Path(old.get("path") or "").exists():
        _mark(marker, dict(old, v=VERSION))
        return None
    try:
        path = create(desktop)
    except Exception as exc:
        log(f"[fe] shortcut   not made: {exc} (`collabosm shortcut` retries)")
        return None
    _mark(marker, {"path": str(path), "at": int(time.time()), "v": VERSION})
    log(f"[fe] shortcut   {path} (`collabosm shortcut` recreates it)")
    return path


def _mark(marker: Path, data: dict[str, object]) -> None:
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass
