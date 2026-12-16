"""Offline VM package builder. Copy the verified serving tree, replace its binary and refresh provenance."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from cache_basalt_build import package

from collabosm.runtime_artifacts import installation_valid, load_manifest, sha256

ROOT = Path(__file__).resolve().parents[1]
STOCK = "basalt-ada-06fd7ec-sm89-qwen4"


def stage(source, binary, cache):
    licensed = load_manifest(ROOT / "src/collabosm/data/runtime-artifacts.json")["runtimes"][STOCK]
    if not installation_valid(source, licensed):
        raise ValueError("stage from the verified stock runtime")
    files = json.loads((source / ".runtime-receipt.json").read_text())["files"]
    paths = ["docs/evidence/basalt-ada-lone-prefill-2026-12-10.patch", "scripts/build_oz_basalt.sh"]
    if binary.name in ("oz-bridge", "oz-dual", "oz-policy"):
        paths += ["docs/evidence/basalt-ada-06fd7ec-oz-bridge.patch"]
        paths += [
            "src/collabosm/oz_h32/" + s
            for s in ("bridge.hpp", "native.cu", "hot.cu", "matrix.cu", "grid.cpp")
        ]
    if binary.name in ("oz-dual", "oz-policy"):
        paths += ["docs/evidence/basalt-ada-06fd7ec-iq4-dual.patch"]
    if binary.name == "oz-policy":
        paths += ["docs/evidence/basalt-ada-06fd7ec-oz-windows.patch", "src/collabosm/oz_h32/windows.hpp"]
    components = {p: sha256(ROOT / p) for p in paths}
    tools = {
        t: subprocess.check_output([t, "--version"], text=True).strip()
        for t in ("/usr/local/cuda/bin/nvcc", "cmake", "g++")
    }
    if licensed["cuda"] not in tools["/usr/local/cuda/bin/nvcc"]:
        raise ValueError("unexpected CUDA version")
    build = {k: licensed[k] for k in ("source_commit", "cuda", "cuda_archs", "driver_min", "glibc_min")}

    def digest(mapping):
        return hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()

    build.update(toolchain_sha256=digest(tools), patchset_sha256=digest(components))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        selected = []
        for name in sorted(files):
            if name in {"build-receipt.json", "SHA256SUMS"}:
                continue
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(binary if name == "bin/basalt" else source / name, dest)
            selected.append(name)
        (root / "build-receipt.json").write_text(
            json.dumps(
                dict(
                    build,
                    tools=tools,
                    components=components,
                    variant=binary.name,
                    executable_sha256=sha256(binary),
                ),
                indent=2,
            )
        )
        selected.append("build-receipt.json")
        build["files"] = selected
        return package(root, cache, build)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["bridge", "dual", "control", "policy"])
    args = parser.parse_args()
    base = Path("/content")
    key, runtime = stage(
        base / "runtime-basalt-qwen4", base / ("oz-" + args.variant), base / ".cache/collabosm/artifacts"
    )
    print(json.dumps({"schema_version": 1, "runtimes": {key: runtime}}))
