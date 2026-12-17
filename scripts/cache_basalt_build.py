"""Register one staged Basalt build for offline reuse via the managed SHA mirror."""

import argparse
import gzip
import json
import os
import re
import tarfile
import tempfile
from pathlib import Path

from collabosm.runtime_artifacts import fingerprint, sha256, valid_object


def package(root: Path, mirror: Path, build: dict) -> tuple[str, dict]:
    """Use only explicitly listed files from a clean staging tree."""
    for name, width in (("source_commit", 40), ("patchset_sha256", 64), ("toolchain_sha256", 64)):
        if not re.fullmatch(f"[0-9a-f]{{{width}}}", build[name]):
            raise ValueError(name)
    files = sorted(set(build["files"]))
    if not {"bin/basalt", "run-basalt.sh", "requirements.txt"} <= set(files):
        raise ValueError("incomplete Basalt stage")
    for name in files:
        path = root / name
        if (
            Path(name).is_absolute()
            or Path(name).as_posix() != name
            or "\\" in name
            or any(part.startswith(".") for part in Path(name).parts)
            or not path.resolve().is_relative_to(root.resolve())
            or path.is_symlink()
            or not path.is_file()
        ):
            raise ValueError(f"invalid stage member {name}")
    runtime = {
        key: build[key]
        for key in (
            "source_commit",
            "cuda",
            "cuda_archs",
            "glibc_min",
            "driver_min",
            "patchset_sha256",
            "toolchain_sha256",
        )
    }
    runtime.update(
        engine="basalt-qwen4",
        platform="linux-x86_64",
        executable="bin/basalt",
        executable_sha256=sha256(root / "bin/basalt"),
        verification="offline build; unqualified",
    )
    mirror.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=mirror) as temp:
        archive = Path(temp) / "basalt.tar.gz"
        with (
            gzip.GzipFile(filename=str(archive), mode="wb", mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w") as bundle,
        ):
            for name in files:
                path = root / name
                info = tarfile.TarInfo("basalt/" + name)
                info.size = path.stat().st_size
                info.mode = 0o755 if name.startswith("bin/") or name.endswith(".sh") else 0o644
                with path.open("rb") as f:
                    bundle.addfile(info, f)
        obj = {"filename": archive.name, "sha256": sha256(archive), "size": archive.stat().st_size}
        target = mirror / "sha256" / obj["sha256"] / archive.name
        target.parent.mkdir(exist_ok=True, parents=True)
        if not target.exists():
            os.replace(archive, target)
        if not valid_object(target, obj):
            raise ValueError("corrupt existing mirror object")
        runtime["artifacts"] = [obj]
    return "basalt-local-" + fingerprint(runtime), runtime


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("stage", "mirror", "build"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    key, runtime = package(args.stage, args.mirror, json.loads(args.build.read_text()))
    print(json.dumps({"schema_version": 1, "runtimes": {key: runtime}}, indent=2))
