#!/usr/bin/env python3
"""Prepare the pinned Orca W4A16 drafter on the Colab VM without copying weights."""

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

REVISION = "Alefita/Qwen4-35B-A3B-Orca-W4A16-vLLM@a0139e2daef27addbc04bc67d589b35ed56be90c"
SHARD = "model-mtp-t2w.safetensors"
SHARD_SHA256 = "68fcc91e6e6c9a1d05b7aac9da91ca2d0ae8c4f1babd0ab51a7e9c2c7d3100e9"
CONFIG_SHA256 = "b878df9676514ca4b71f2917090dda3a7926498aeac0c3165b5139e74df0ea07"


def check_digest(path: Path, expected: str) -> None:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def prepare(source: Path, destination: Path) -> None:
    if (source / ".collabosm-revision").read_text(encoding="utf-8").strip() != REVISION:
        raise ValueError("The source directory does not contain the pinned Orca W4A16 snapshot")
    shard = source / SHARD
    config = source / "config.json"
    check_digest(shard, SHARD_SHA256)
    check_digest(config, CONFIG_SHA256)

    def check_destination() -> None:
        weights = destination / "model.safetensors"
        if list(destination.glob("*.safetensors")) != [weights]:
            raise ValueError(f"Expected exactly one safetensors shard at {destination}")
        if weights.is_symlink() or not weights.samefile(shard):
            raise ValueError(f"The draft weights at {destination} do not link to {shard}")
        check_digest(destination / "config.json", CONFIG_SHA256)

    if destination.exists():
        check_destination()
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".mtp-") as staging:
        draft = Path(staging) / "draft"
        draft.mkdir()
        os.link(shard, draft / "model.safetensors")
        shutil.copyfile(config, draft / "config.json")
        try:
            draft.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            check_destination()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing MODEL_DIR for the pinned checkpoint")
    parser.add_argument("destination", type=Path, help="Draft directory on the same filesystem")
    args = parser.parse_args()
    try:
        prepare(args.source, args.destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(args.destination.resolve())


if __name__ == "__main__":
    main()
