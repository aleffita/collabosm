from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from collabosm import runtime_artifacts as artifacts
from collabosm.config import PACKAGE_DIR, VM_DIR

DATA_DIR = PACKAGE_DIR / "data"


def spec(content: bytes, filename: str = "runtime.tar.gz") -> dict:
    return {
        "filename": filename,
        "url": "https://example.test/" + filename,
        "sha256": hashlib.sha256(content).hexdigest(),
        "size": len(content),
    }


def object_path(root: Path, artifact: dict) -> Path:
    return root / "sha256" / artifact["sha256"] / artifact["filename"]


def test_manifest_and_vllm_lock_agree() -> None:
    manifest = artifacts.load_manifest(DATA_DIR / "runtime-artifacts.json")
    runtime = manifest["runtimes"]["vllm-qwen4-8fd55d77-cu132-py312"]
    lock = DATA_DIR / runtime["requirements_file"]
    assert artifacts.sha256(lock) == runtime["requirements_sha256"]
    text = lock.read_text()
    assert runtime["artifacts"][0]["url"] in text
    assert "--extra-index-url https://download.pytorch.org/whl/cu132" in text
    assert "torch==2.14.0+cu132" in text


def test_llama_adapter_default_resolves_to_pinned_release_artifacts() -> None:
    manifest = artifacts.load_manifest(DATA_DIR / "runtime-artifacts.json")
    adapter = (VM_DIR / "llamacpp.sh").read_text()
    default = re.search(r"runtime=\$\{LLAMA_ARTIFACT_ID:-([^}]+)\}", adapter)
    assert default is not None
    runtime = manifest["runtimes"][default.group(1)]
    assert runtime["engine"] == "llamacpp"
    assert len(runtime["source_commit"]) == 40
    assert len(runtime["artifacts"]) == 2  # engine plus its matching CUDA runtime libraries
    assert all("/" + runtime["version"] + "/" in a["url"] for a in runtime["artifacts"])


def test_verified_cache_hit_does_not_access_network(tmp_path: Path) -> None:
    artifact = spec(b"verified binary")
    cached = object_path(tmp_path, artifact)
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"verified binary")

    def offline(*args, **kwargs):
        pytest.fail("a valid object should not access the network")

    assert artifacts.fetch_object(artifact, tmp_path, opener=offline) == cached


def test_read_only_mirror_and_corrupt_local_recovery(tmp_path: Path) -> None:
    artifact = spec(b"good")
    cached = object_path(tmp_path / "cache", artifact)
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"evil")
    mirrored = object_path(tmp_path / "mirror", artifact)
    mirrored.parent.mkdir(parents=True)
    mirrored.write_bytes(b"good")
    result = artifacts.fetch_object(artifact, tmp_path / "cache", tmp_path / "mirror")
    assert result.read_bytes() == b"good"
    assert mirrored.read_bytes() == b"good"


@pytest.mark.parametrize("content", [b"oops", b"short", b"exceeds declared size"])
def test_bad_download_never_becomes_a_cached_object(tmp_path: Path, content: bytes) -> None:
    artifact = spec(b"good")
    with pytest.raises(ValueError, match="size|SHA-256"):
        artifacts.fetch_object(artifact, tmp_path, opener=lambda *a, **kw: io.BytesIO(content))
    assert not object_path(tmp_path, artifact).exists()
    assert not list(tmp_path.rglob(".download-*"))


def archive_with_file(name: str, content: bytes) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        info = tarfile.TarInfo(name)
        info.size = len(content)
        info.mode = 0o755
        archive.addfile(info, io.BytesIO(content))
    return output.getvalue()


@pytest.mark.skipif(os.name == "nt", reason="runs a POSIX executable from a test archive")
def test_atomic_install_receipt_reuse_and_repair(tmp_path: Path) -> None:
    content = archive_with_file("runtime/llama-server", b"#!/bin/sh\necho test-version\n")
    runtime = {"artifacts": [spec(content)], "source_commit": "pinned"}
    calls = []

    def download(*args, **kwargs):
        calls.append(1)
        return io.BytesIO(content)

    destination, cache = tmp_path / "bin", tmp_path / "cache"
    artifacts.install_llama(runtime, destination, cache, opener=download)
    assert artifacts.installation_valid(destination, runtime)
    artifacts.install_llama(runtime, destination, cache, opener=download)
    assert len(calls) == 1
    (destination / "llama-server").write_text("corruption")
    assert not artifacts.installation_valid(destination, runtime)
    artifacts.install_llama(runtime, destination, cache, opener=download)
    assert artifacts.installation_valid(destination, runtime)
    assert len(calls) == 1  # repairs from the digest-verified archive, without a download


def test_traversal_archive_preserves_previous_install(tmp_path: Path) -> None:
    content = archive_with_file("../escape", b"no")
    runtime = {"artifacts": [spec(content)]}
    destination = tmp_path / "bin"
    destination.mkdir()
    (destination / "previous").write_text("keep")
    with pytest.raises(tarfile.TarError):
        artifacts.install_llama(runtime, destination, tmp_path / "cache", opener=lambda *a, **kw: io.BytesIO(content))
    assert (destination / "previous").read_text() == "keep"
    assert not (tmp_path / "escape").exists()


def test_invalid_receipt_cannot_read_outside_install(tmp_path: Path) -> None:
    destination = tmp_path / "bin"
    destination.mkdir()
    runtime = {"artifacts": []}
    (destination / ".runtime-receipt.json").write_text(
        json.dumps({"fingerprint": artifacts.fingerprint(runtime), "files": {"../outside": "digest"}})
    )
    assert not artifacts.installation_valid(destination, runtime)


def test_incompatible_platform_fails_before_download(monkeypatch) -> None:
    monkeypatch.setattr(artifacts.platform, "system", lambda: "Linux")
    monkeypatch.setattr(artifacts.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(artifacts.platform, "libc_ver", lambda: ("glibc", "2.35"))
    runtime = {"glibc_min": "2.38", "driver_min": "570.26", "cuda_archs": ["89"]}
    with pytest.raises(ValueError, match="glibc"):
        artifacts.check_platform(runtime, driver="595.45", sm="89")
    monkeypatch.setattr(artifacts.platform, "libc_ver", lambda: ("glibc", "2.39"))
    with pytest.raises(ValueError, match="driver"):
        artifacts.check_platform(runtime, driver="550.54", sm="89")
    artifacts.check_platform(runtime, driver="595.45", sm="89")


def test_vllm_lock_is_verified_before_local_wheel_substitution(tmp_path: Path, monkeypatch) -> None:
    artifact = spec(b"wheel", "vllm.whl")
    lock = tmp_path / "requirements.lock"
    lock.write_text("vllm @ " + artifact["url"] + " --hash=sha256:" + artifact["sha256"] + "\n")
    runtime = {"artifacts": [artifact], "requirements_sha256": artifacts.sha256(lock)}
    wheel = tmp_path / artifact["filename"]
    wheel.write_bytes(b"wheel")
    monkeypatch.setattr(artifacts, "fetch_object", lambda *a, **kw: wheel)
    output = tmp_path / "effective.lock"
    artifacts.prepare_vllm_requirements(runtime, lock, output, tmp_path / "cache")
    assert wheel.as_uri() in output.read_text()
    assert artifact["url"] not in output.read_text()
    assert artifact["sha256"] in output.read_text()
    lock.write_text("altered dependencies")
    with pytest.raises(ValueError, match="lock digest"):
        artifacts.prepare_vllm_requirements(runtime, lock, output, tmp_path / "cache")


def test_forward_compat_requires_working_driver_api(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(artifacts.platform, "system", lambda: "Linux")
    monkeypatch.setattr(artifacts.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(artifacts.platform, "libc_ver", lambda: ("glibc", "2.35"))
    (tmp_path / "libcuda.so.1").write_bytes(b"test library")
    monkeypatch.setenv("RUNTIME_CUDA_COMPAT_LIBDIR", str(tmp_path))

    class WorkingDriver:
        def cuInit(self, flags):
            return 0

        def cuDriverGetVersion(self, pointer):
            pointer._obj.value = 13020
            return 0

    monkeypatch.setattr(artifacts.ctypes, "CDLL", lambda path: WorkingDriver())
    runtime = {"cuda": "13.2", "glibc_min": "2.35", "driver_min": "595.0", "cuda_archs": ["89"]}
    artifacts.check_platform(runtime, driver="580.82.07", sm="89")
    with pytest.raises(ValueError, match="driver"):
        artifacts.check_platform(runtime, driver="550.54", sm="89")

    class UnsupportedDriver(WorkingDriver):
        def cuInit(self, flags):
            return 804

    monkeypatch.setattr(artifacts.ctypes, "CDLL", lambda path: UnsupportedDriver())
    with pytest.raises(ValueError, match="804"):
        artifacts.check_platform(runtime, driver="580.82.07", sm="89")


def test_pinned_kernel_selection_fetches_only_common_and_one_sm(tmp_path: Path, monkeypatch) -> None:
    manifest = artifacts.load_manifest(DATA_DIR / "runtime-artifacts.json")
    runtime = manifest["runtimes"]["vllm-qwen4-8fd55d77-cu132-py312"]
    downloaded = []

    def fetch(artifact, *args):
        downloaded.append(artifact["package"])
        return tmp_path / artifact["filename"]

    monkeypatch.setattr(artifacts, "fetch_object", fetch)
    output = tmp_path / "kernels.lock"
    artifacts.prepare_vllm_kernels(runtime, "89", output, tmp_path)
    assert downloaded == ["flashinfer-cubin", "flashinfer-jit-cache", "flashinfer-jit-cache-sm89"]
    assert output.read_text().count("--hash=sha256:") == 3
    assert "sm100" not in output.read_text()
    with pytest.raises(ValueError, match="no pinned"):
        artifacts.prepare_vllm_kernels(runtime, "75", output, tmp_path)
    assert len(downloaded) == 3


@pytest.mark.parametrize("failure", ["", "missing-selected", "unrelated", "version", "unexpected-provider"])
def test_minimal_kernel_dependency_exception_is_exact(monkeypatch, failure: str) -> None:
    manifest = artifacts.load_manifest(DATA_DIR / "runtime-artifacts.json")
    runtime = manifest["runtimes"]["vllm-qwen4-8fd55d77-cu132-py312"]
    version = "0.7.6.post1+cu130"

    def dist(name, version, requires=()):
        return SimpleNamespace(metadata={"Name": name}, version=version, requires=requires)

    distributions = [
        dist("flashinfer-python", "0.7.6.post1"),
        dist("flashinfer-cubin", "0.7.6.post1"),
        dist("flashinfer-jit-cache", version, [
            f"flashinfer-jit-cache-{p}=={version}" for p in runtime["kernels"]["optional_providers"]
        ]),
        dist("flashinfer-jit-cache-sm89", version),
        dist("vllm", "test", ["flashinfer-python==0.7.6.post1"]),
    ]
    if failure == "missing-selected":
        distributions = [d for d in distributions if d.metadata["Name"] != "flashinfer-jit-cache-sm89"]
    elif failure == "unrelated":
        distributions[-1].requires.append("missing-package>=1")
    elif failure == "version":
        distributions[1].version = "0.7.5"
    elif failure == "unexpected-provider":
        distributions.append(dist("flashinfer-jit-cache-sm80", "0.7.5+cu130"))
    monkeypatch.setattr(artifacts.importlib.metadata, "distributions", lambda: distributions)
    if failure:
        with pytest.raises(ValueError, match="package|dependency|provider"):
            artifacts.check_vllm_environment(runtime, "89")
    else:
        artifacts.check_vllm_environment(runtime, "89")
