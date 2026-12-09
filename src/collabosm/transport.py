"""One private OpenSSH master/forward per Colab allocation, without VM teardown."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import socket
import stat
import subprocess
import sys
from pathlib import Path


class SSHTransport:
    def __init__(self, state_dir: Path) -> None:
        self.folder = state_dir / "ssh"
        self.base: str | None = None
        self.endpoint: str | None = None
        self.socket_path: Path | None = None

    def ensure(self, session: str, endpoint: str, remote_port: int = 8090, *, recover_stale: bool = False) -> str:
        if os.name == "nt":
            raise RuntimeError("Run the control plane inside WSL for the Colab SSH transport")
        import fcntl

        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        identity = hashlib.sha256((endpoint if remote_port == 8090 else f"{endpoint}:{remote_port}").encode()).hexdigest()[:16]
        with (self.folder / (identity + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._ensure_locked(session, endpoint, remote_port, identity, recover_stale=recover_stale)

    def _ensure_locked(self, session: str, endpoint: str, remote_port: int, identity: str, *, recover_stale: bool) -> str:
        # Unix-domain sockets have a small path limit. Use the WSL home, not the checkout path.
        control = self.folder / identity
        receipt = self.folder / (identity + ".json")
        if len(os.fsencode(control)) > 95:
            raise RuntimeError("SSH state directory path is too long for a ControlPath")
        common = ["ssh", "-S", str(control), f"root@collabosm-{identity}"]
        command_env = {**os.environ, "LC_ALL": "C"}
        if self.endpoint != endpoint and receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved.get("endpoint") == endpoint and saved.get("remote_port", 8090) == remote_port:
                self.endpoint, self.base = endpoint, saved["base"]
        check = subprocess.run([*common[:3], "-O", "check", common[3]], capture_output=True, timeout=10, env=command_env)
        if check.returncode == 0:
            if self.endpoint == endpoint and self.base:
                self.socket_path = control
                return self.base
            raise RuntimeError("A live SSH master has no matching forwarding receipt")
        # An abrupt host shutdown can leave a socket inode with no listening process.
        # Unlink only a refused Unix socket while holding this endpoint's lock.
        try:
            mode = control.lstat().st_mode
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISSOCK(mode) or b"Connection refused" not in check.stderr:
                raise RuntimeError("SSH control path cannot be safely recovered")
            control.unlink()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        # The bridge runs the official CLI with assignment disabled: reconnect must never rent a VM.
        bridge = [sys.executable, "-m", "collabosm.colab.cli_bridge", "ssh", "--proxy-mode", "-s", session]
        if recover_stale:
            bridge.append("--force")
        proxy = shlex.join(bridge)
        args = [
            "ssh", "-fNT", "-M", "-S", str(control),
            "-o", "ControlPersist=600", "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3",
            "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={self.folder / (identity + '.known_hosts')}",
            "-o", f"HostKeyAlias=collabosm-{identity}", "-o", f"ProxyCommand={proxy}",
            "-L", f"127.0.0.1:{port}:127.0.0.1:{int(remote_port)}", common[3],
        ]
        res = subprocess.run(args, capture_output=True, text=True, timeout=90, env=command_env)
        if res.returncode:
            raise RuntimeError("SSH forward failed: " + (res.stderr or "unknown error")[-300:])
        check = subprocess.run([*common[:3], "-O", "check", common[3]], capture_output=True, timeout=10, env=command_env)
        if check.returncode:
            raise RuntimeError("SSH started without a usable multiplexing socket")
        self.base, self.endpoint, self.socket_path = f"http://127.0.0.1:{port}", endpoint, control
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps({"endpoint": endpoint, "base": self.base, "remote_port": remote_port}))
        os.replace(temporary, receipt)
        return self.base

    def exec_python(self, code: str, *, timeout: float = 60) -> tuple[bool, str]:
        if not self.socket_path or not self.endpoint:
            return False, "SSH transport is not connected"
        identity = self.socket_path.name
        result = subprocess.run(
            ["ssh", "-S", str(self.socket_path), "-o", "ControlMaster=no", "-o", "BatchMode=yes",
             "-o", "ConnectTimeout=10", "-o", "ConnectionAttempts=1", f"root@collabosm-{identity}", "python3", "-"],
            input=code, text=True, capture_output=True, timeout=timeout,
        )
        return result.returncode == 0, result.stdout + result.stderr

    def close(self) -> None:
        if self.socket_path and self.endpoint:
            identity = self.socket_path.name
            subprocess.run(
                ["ssh", "-S", str(self.socket_path), "-O", "exit", f"root@collabosm-{identity}"],
                capture_output=True, timeout=10,
            )
        self.base = None
