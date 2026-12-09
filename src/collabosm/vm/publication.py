"""Independent, idempotent public publication; never manages the model process."""

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from credentials import rotate
from runtime_artifacts import fetch_object


def alive(record):
    try:
        stat = Path(f"/proc/{record['pid']}/stat").read_text().split()
        return stat[2] != 'Z' and stat[21] == record["start_ticks"]
    except (KeyError, OSError):
        return False


def spawn(argv, log):
    with log.open("ab") as output:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True, close_fds=True)
    return {"pid": process.pid, "start_ticks": Path(f"/proc/{process.pid}/stat").read_text().split()[21]}


def publish(root, action, runtime_port=8090):
    receipt = root / ".publication-processes.json"
    data = json.loads(receipt.read_text()) if receipt.exists() else {}
    if action == "status":
        if data.get("url") and all(alive(data.get(k, {})) for k in ("gateway", "tunnel")):
            return {"stage": "ready", "url": data["url"], "generation": data["generation"]}
        return {"stage": "disabled"}
    if action == "start" and data.get("url") and all(alive(data.get(k, {})) for k in ("gateway", "tunnel")):
        return {"stage": "ready", "url": data["url"], "generation": data["generation"]}
    for key in ("gateway", "tunnel"):
        if alive(data.get(key, {})):
            os.kill(data[key]["pid"], signal.SIGTERM)
    endpoint_path = root / "endpoint.json"
    endpoint = json.loads(endpoint_path.read_text()) if endpoint_path.exists() else {"port": runtime_port}
    endpoint.update(url=None, publication=None)
    endpoint_path.write_text(json.dumps(endpoint))
    if action == "stop":
        receipt.unlink(missing_ok=True)
        (root / "public-keys.json").unlink(missing_ok=True)
        (root / "public-default-key.txt").unlink(missing_ok=True)
        return {"stage": "disabled"}
    time.sleep(0.5)
    manifest = json.loads((root / "runtime-artifacts.json").read_text())
    artifact = manifest["publications"]["cloudflared"]
    binary = fetch_object(artifact, root / ".cache/collabosm/artifacts")
    binary.chmod(0o755)
    keys, secret = rotate(root / "public-keys.json")
    secret_path = root / "public-default-key.txt"
    secret_path.write_text(secret)
    secret_path.chmod(0o600)
    secret = None
    gateway = spawn([sys.executable, str(root / "public_gateway.py"), "--port", "8091", "--runtime-port", str(runtime_port)],
                    root / "public-gateway.log")
    tunnel_log = root / "tunnel.log"
    tunnel_log.write_text("")
    tunnel = spawn([str(binary), "tunnel", "--url", "http://127.0.0.1:8091", "--no-autoupdate"], tunnel_log)
    data = {"gateway": gateway, "tunnel": tunnel, "generation": keys["generation"], "url": None}
    receipt.write_text(json.dumps(data))
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", tunnel_log.read_text(errors="replace"))
        if match:
            data["url"] = match.group(0)
            receipt.write_text(json.dumps(data))
            publication = {"stage": "ready", "url": data["url"], "generation": keys["generation"]}
            endpoint.update(url=data["url"], publication=publication)
            endpoint_path.write_text(json.dumps(endpoint))
            return publication
        if not alive(tunnel) or not alive(gateway):
            for record in (gateway, tunnel):
                if alive(record): os.kill(record['pid'], signal.SIGTERM)
            detail = (tunnel_log.read_text(errors='replace').strip().splitlines() or ['no tunnel output'])[-1][-300:]
            raise RuntimeError("Public tunnel exited: " + detail + "; local runtime remains available")
        time.sleep(1)
    for record in (gateway, tunnel):
        if alive(record): os.kill(record['pid'], signal.SIGTERM)
    raise RuntimeError("Cloudflare URL was not published; local runtime remains available")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "rotate", "stop", "status"))
    parser.add_argument("--runtime-port", type=int, default=8090)
    args = parser.parse_args()
    root = Path("/content")
    with (root / ".publication.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            print("PUBLICATION " + json.dumps(publish(root, args.action, args.runtime_port)))
        except Exception as exc:
            print("PUBLICATION " + json.dumps({"stage": "failed", "error": str(exc)}))
            raise SystemExit(1) from None
