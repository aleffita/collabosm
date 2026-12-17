"""Export scoped credentials locally on the gateway host. Never print credentials."""
import argparse
import hmac
import os
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gwen", action="store_true", help="Also export inference and notebook/diagnostics credentials")
    args = parser.parse_args()
    if os.name != "posix":
        parser.error("Run once as the Linux user hosting the gateway. Room clients run natively on Windows.")
    root = Path.home() / ".config" / "collabosm"
    key = (root / "local-key").read_bytes().strip()
    if not key:
        parser.error("Start the gateway to create the local identity first")
    target = root / "clients"
    target.mkdir(mode=0o700, exist_ok=True)
    if target.is_symlink() or target.stat().st_uid != os.getuid():
        parser.error("Expected a private local clients directory")
    target.chmod(0o700)
    for scope in (("chat", "inference", "research") if args.gwen else ("chat",)):
        value = hmac.digest(key, f"collabosm/{scope}/v1".encode(), "sha256").hex()
        path = target / f"{scope}.key"
        with tempfile.NamedTemporaryFile(dir=target, delete=False) as f:
            f.write((value + "\n").encode())
        os.replace(f.name, path)
        print(f"{scope}: {path}")


if __name__ == "__main__":
    main()
