"""Verified runtime objects and atomic installs; also uploaded as a standalone VM tool.

The checked-in manifest is the trust anchor. A Drive directory is an optional,
read-only mirror of ``sha256/<digest>/<filename>`` objects, never an authority.
Artifact resolution has no collabosm imports or third-party dependencies. The
isolated vLLM metadata check lazily uses that environment's pinned packaging.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("runtimes"), dict):
        raise ValueError("unsupported runtime artifact manifest")
    for runtime in data["runtimes"].values():
        kernel_artifacts = runtime.get("kernels", {}).get("artifacts", {}).values()
        for artifact in [*runtime["artifacts"], *kernel_artifacts]:
            if not re.fullmatch(r"[a-f0-9]{64}", artifact["sha256"]):
                raise ValueError("artifact requires a SHA-256 digest")
            if (
                artifact["filename"] in ("", ".", "..")
                or Path(artifact["filename"]).name != artifact["filename"]
                or "/" in artifact["filename"]
                or "\\" in artifact["filename"]
            ):
                raise ValueError("artifact filename must be a basename")
            if not isinstance(artifact["size"], int) or artifact["size"] <= 0:
                raise ValueError("artifact requires a positive size")
            if artifact.get("url") is not None:
                url = urllib.parse.urlsplit(artifact["url"])
                if url.scheme != "https" or url.username or url.password:
                    raise ValueError("artifact URL must use HTTPS without credentials")
    return data


def valid_object(path: Path, artifact: dict[str, Any]) -> bool:
    return (
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == artifact["size"]
        and sha256(path) == artifact["sha256"]
    )


def fetch_object(
    artifact: dict[str, Any], cache: Path, mirror: Path | None = None, *, opener: Any = None
) -> Path:
    """Return only a size/digest-verified object; interrupted writes never become hits."""
    relative = Path("sha256") / artifact["sha256"] / artifact["filename"]
    target = cache / relative
    if valid_object(target, artifact):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    mirror_object = mirror / relative if mirror else None
    fd, temporary = tempfile.mkstemp(prefix=".download-", dir=target.parent)
    staged = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as destination:
            if mirror_object and valid_object(mirror_object, artifact):
                with mirror_object.open("rb") as source:
                    shutil.copyfileobj(source, destination, 1 << 20)
            else:
                if not artifact.get("url"):
                    raise ValueError("artifact is mirror-only and no verified local object is available")
                request = urllib.request.Request(artifact["url"], headers={"User-Agent": "collabosm-runtime/1"})
                with (opener or urllib.request.urlopen)(request, timeout=300) as response:
                    # Reject redirected credentials or plaintext even when the origin was HTTPS.
                    final_url = urllib.parse.urlsplit(response.geturl()) if hasattr(response, "geturl") else None
                    if final_url and (final_url.scheme != "https" or final_url.username or final_url.password):
                        raise ValueError("unsafe artifact redirect")
                    copied = 0
                    while chunk := response.read(1 << 20):
                        copied += len(chunk)
                        if copied > artifact["size"]:
                            raise ValueError("artifact exceeds declared size")
                        destination.write(chunk)
            destination.flush()
            os.fsync(destination.fileno())
        if not valid_object(staged, artifact):
            raise ValueError(f"artifact size/SHA-256 mismatch: {artifact['filename']}")
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    return target


def fingerprint(runtime: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest()


def installation_valid(destination: Path, runtime: dict[str, Any]) -> bool:
    try:
        receipt = json.loads((destination / ".runtime-receipt.json").read_text())
        if receipt["fingerprint"] != fingerprint(runtime) or not receipt["files"]:
            return False
        for name, digest in receipt["files"].items():
            path = destination / name
            if not path.resolve().is_relative_to(destination.resolve()) or not path.is_file() or sha256(path) != digest:
                return False
        return True
    except (OSError, ValueError, KeyError):
        return False


def check_platform(runtime: dict[str, Any], *, driver: str, sm: str) -> None:
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError("this runtime artifact requires Linux x86_64")
    libc_name, libc = platform.libc_ver()
    required = tuple(map(int, runtime.get("glibc_min", "2.35").split(".")))
    if libc_name != "glibc" or not libc or tuple(map(int, libc.split("."))) < required:
        raise ValueError(f"runtime requires glibc >= {runtime.get('glibc_min')}; found {libc_name} {libc}")
    if not re.fullmatch(r"\d+(?:\.\d+)+", driver):
        raise ValueError("cannot determine NVIDIA driver version")
    if tuple(map(int, driver.split("."))) < tuple(map(int, runtime["driver_min"].split("."))):
        # NVIDIA supports cuda-compat-13-2 on R580 datacenter drivers. The caller
        # must explicitly select the pinned per-app package; prove it works here.
        compat = os.environ.get("RUNTIME_CUDA_COMPAT_LIBDIR")
        if runtime.get("cuda") != "13.2" or not compat or int(driver.split(".")[0]) != 580:
            raise ValueError(f"runtime requires NVIDIA driver >= {runtime['driver_min']}; found {driver}")
        probe_cuda_compat(Path(compat))
    if sm not in runtime["cuda_archs"]:
        raise ValueError(f"runtime has no declared CUDA architecture for sm_{sm}")


def probe_cuda_compat(directory: Path) -> None:
    library = directory / "libcuda.so.1"
    if not library.is_file():
        raise ValueError("CUDA compatibility library is missing")
    cuda = ctypes.CDLL(str(library))
    result = cuda.cuInit(0)
    if result != 0:
        raise ValueError(f"CUDA compatibility cuInit failed with code {result} (803/804 mean unsupported pairing)")
    version = ctypes.c_int()
    result = cuda.cuDriverGetVersion(ctypes.byref(version))
    if result != 0 or version.value < 13020:
        raise ValueError(f"CUDA compatibility driver API is insufficient: result={result}, version={version.value}")


def install_cuda_compat(runtime: dict[str, Any], destination: Path, cache: Path, mirror: Path | None) -> Path:
    relative = Path("usr/local/cuda-13.2/compat")
    if installation_valid(destination, runtime):
        return destination / relative
    package = fetch_object(runtime["artifacts"][0], cache, mirror)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".compat-stage-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        root = stage / "root"
        subprocess.run(["dpkg-deb", "--extract", str(package), str(root)], check=True, capture_output=True)
        if not (root / relative / "libcuda.so.1").is_file():
            raise ValueError("CUDA compatibility package has no expected libcuda.so.1")
        receipt = {
            "fingerprint": fingerprint(runtime),
            "files": {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*")) if p.is_file()},
            "verification": "package-digest-only; cuInit probe runs on the assigned GPU",
        }
        (root / ".runtime-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        backup = stage / "previous"
        if destination.exists():
            destination.rename(backup)
        try:
            root.rename(destination)
        except OSError:
            if backup.exists():
                backup.rename(destination)
            raise
    return destination / relative


def install_llama(
    runtime: dict[str, Any], destination: Path, cache: Path, mirror: Path | None = None, *, opener: Any = None
) -> None:
    if installation_valid(destination, runtime):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".runtime-stage-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        combined = stage / "bin"
        combined.mkdir()
        for index, artifact in enumerate(runtime["artifacts"]):
            archive = fetch_object(artifact, cache, mirror, opener=opener)
            unpack = stage / str(index)
            unpack.mkdir()
            with tarfile.open(archive, "r:gz") as bundle:
                # Python 3.12+ data_filter rejects traversal, devices and escaping links.
                bundle.extractall(unpack, filter="data")
            roots = list(unpack.iterdir())
            if len(roots) != 1 or not roots[0].is_dir():
                raise ValueError("runtime archive must have one root directory")
            for entry in roots[0].iterdir():
                target = combined / entry.name
                if target.exists() or target.is_symlink():
                    raise ValueError(f"duplicate runtime archive entry: {entry.name}")
                if entry.is_dir():
                    shutil.copytree(entry, target, symlinks=True)
                else:
                    shutil.copy2(entry, target, follow_symlinks=False)
        server = combined / "llama-server"
        if not server.is_file():
            raise ValueError("runtime archive has no llama-server")
        server.chmod(0o755)
        env = dict(os.environ, LD_LIBRARY_PATH=str(combined) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
        smoke = subprocess.run([str(server), "--version"], env=env, capture_output=True, text=True, timeout=120)
        if smoke.returncode:
            raise ValueError("runtime failed --version: " + (smoke.stderr or smoke.stdout)[-500:])
        files = {
            str(p.relative_to(combined)): sha256(p)
            for p in sorted(combined.rglob("*"))
            if p.is_file()
        }
        receipt = {"fingerprint": fingerprint(runtime), "files": files, "verification": "binary-smoke-only"}
        (combined / ".runtime-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        # Keep the old install recoverable until replacement succeeds.
        backup = stage / "previous"
        if destination.exists():
            destination.rename(backup)
        try:
            combined.rename(destination)
        except OSError:
            if backup.exists():
                backup.rename(destination)
            raise


def install_basalt(runtime: dict[str, Any], destination: Path, cache: Path, mirror: Path | None = None) -> None:
    """Install the single pinned Basalt runtime archive with an immutable receipt."""
    if installation_valid(destination, runtime):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".runtime-stage-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        archive = fetch_object(runtime["artifacts"][0], cache, mirror)
        unpack = stage / "unpack"
        unpack.mkdir()
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(unpack, filter="data")
        roots = list(unpack.iterdir())
        if len(roots) != 1 or not roots[0].is_dir():
            raise ValueError("Basalt runtime archive must have one root directory")
        root = roots[0]
        executable = root / runtime["executable"]
        if not executable.is_file() or sha256(executable) != runtime["executable_sha256"]:
            raise ValueError("Basalt executable SHA-256 mismatch")
        executable.chmod(executable.stat().st_mode | 0o111)
        files = {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}
        (root / ".runtime-receipt.json").write_text(json.dumps({
            "fingerprint": fingerprint(runtime), "files": files,
            "verification": "archive-and-executable-digest; " + runtime.get("verification", "unqualified"),
        }, indent=2) + "\n")
        backup = stage / "previous"
        if destination.exists():
            destination.rename(backup)
        try:
            root.rename(destination)
        except OSError:
            if backup.exists():
                backup.rename(destination)
            raise


def prepare_vllm_requirements(
    runtime: dict[str, Any], lock: Path, output: Path, cache: Path, mirror: Path | None = None
) -> None:
    if sha256(lock) != runtime["requirements_sha256"]:
        raise ValueError("vLLM dependency lock digest mismatch")
    artifact = runtime["artifacts"][0]
    wheel = fetch_object(artifact, cache, mirror)
    requirements = lock.read_text(encoding="utf-8")
    if requirements.count(artifact["url"]) != 1:
        raise ValueError("dependency lock does not reference the pinned runtime wheel exactly once")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(requirements.replace(artifact["url"], wheel.resolve().as_uri()), encoding="utf-8")


def selected_kernel_artifacts(runtime: dict[str, Any], sm: str) -> list[dict[str, Any]]:
    """Select the pinned shim, common cubins and one compatible SM provider."""
    kernels = runtime["kernels"]
    provider = kernels["providers"].get(sm)
    if provider is None:
        raise ValueError(f"no pinned FlashInfer kernel provider for sm_{sm}")
    return [kernels["artifacts"][name] for name in ("cubin", "shim", provider)]


def prepare_vllm_kernels(
    runtime: dict[str, Any], sm: str, output: Path, cache: Path, mirror: Path | None = None
) -> None:
    # Upstream's all-architecture shim declares every provider as a dependency.
    # Its supported minimal mode deliberately installs only one, with --no-deps.
    lines = []
    for artifact in selected_kernel_artifacts(runtime, sm):
        wheel = fetch_object(artifact, cache, mirror)
        lines.append(f"{artifact['package']} @ {wheel.resolve().as_uri()} --hash=sha256:{artifact['sha256']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_vllm_environment(runtime: dict[str, Any], sm: str) -> None:
    """Check all dependencies, permitting only upstream's exact minimal shim layout.

    Run with the isolated runtime Python: packaging is a pinned dependency there.
    No CUDA calls or imports of GPU runtimes are needed for this metadata check.
    """
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    kernels = runtime["kernels"]
    selected = selected_kernel_artifacts(runtime, sm)
    expected = {canonicalize_name(a["package"]): a["version"] for a in selected}
    expected["flashinfer-python"] = kernels["flashinfer_version"]
    installed = {canonicalize_name(d.metadata["Name"]): d for d in importlib.metadata.distributions()}
    for name, version in expected.items():
        if name not in installed or installed[name].version != version:
            raise ValueError(f"pinned runtime package missing or mismatched: {name}=={version}")
    optional = {f"flashinfer-jit-cache-{p}" for p in kernels["optional_providers"]} - expected.keys()
    shim_version = expected["flashinfer-jit-cache"]
    for name in optional & installed.keys():
        if installed[name].version != shim_version:
            raise ValueError(f"incompatible additional FlashInfer provider: {name}")
    for name, distribution in installed.items():
        for text in distribution.requires or []:
            requirement = Requirement(text)
            if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                continue
            target = canonicalize_name(requirement.name)
            if target not in installed:
                if (
                    name == "flashinfer-jit-cache"
                    and target in optional
                    and str(requirement.specifier) == f"=={shim_version}"
                    and not requirement.url
                ):
                    continue
                raise ValueError(f"unsatisfied runtime dependency: {name} requires {requirement}")
            if requirement.specifier and installed[target].version not in requirement.specifier:
                raise ValueError(f"incompatible runtime dependency: {name} requires {requirement}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=[
        "llama", "basalt", "vllm-requirements", "vllm-kernels", "vllm-check", "fingerprint", "cuda-compat"
    ])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--cache", type=Path, default=Path("/content/.cache/collabosm/artifacts"))
    parser.add_argument("--mirror", type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--commit")
    parser.add_argument("--driver")
    parser.add_argument("--sm")
    args = parser.parse_args()
    try:
        registry = load_manifest(args.manifest)
        runtime = registry["runtimes"].get(args.runtime)
        if runtime is None:
            raise ValueError(f"no pinned artifact set for {args.runtime}; compilation is not automatic")
        if args.commit and runtime["source_commit"] != args.commit:
            raise ValueError("recipe source commit differs from pinned artifact source")
        if args.operation == "vllm-check":
            check_vllm_environment(runtime, args.sm or "")
            return
        if args.operation == "fingerprint":
            if args.driver or args.sm:
                check_platform(runtime, driver=args.driver or "", sm=args.sm or "")
            print(fingerprint(runtime))
            return
        check_platform(runtime, driver=args.driver or "", sm=args.sm or "")
        if args.destination is None:
            raise ValueError("destination is required")
        if args.operation == "cuda-compat":
            print(install_cuda_compat(runtime, args.destination, args.cache, args.mirror))
        elif args.operation == "basalt":
            install_basalt(runtime, args.destination, args.cache, args.mirror)
        elif args.operation == "llama":
            install_llama(runtime, args.destination, args.cache, args.mirror)
        elif args.operation == "vllm-kernels":
            prepare_vllm_kernels(runtime, args.sm or "", args.destination, args.cache, args.mirror)
        else:
            if args.lock is None:
                raise ValueError("dependency lock is required")
            prepare_vllm_requirements(runtime, args.lock, args.destination, args.cache, args.mirror)
    except (ValueError, OSError, KeyError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"runtime artifact: {exc}") from exc


if __name__ == "__main__":
    main()
