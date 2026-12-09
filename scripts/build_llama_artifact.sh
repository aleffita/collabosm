#!/usr/bin/env bash
# Explicit maintenance build for a glibc-2.35 Colab image. Never called by bootstrap.
# Run on an authorized VM (or Linux build host) with CUDA 12.8+ and CMake/Ninja/G++.
# Example: LLAMA_BUILD_OUTPUT=/content/artifacts bash build_llama_artifact.sh
set -euo pipefail

commit=6668410446f992b372f645730ba25ec98c2439ea
output=${LLAMA_BUILD_OUTPUT:?Set LLAMA_BUILD_OUTPUT to a dedicated artifact directory}
archs=${LLAMA_BUILD_ARCHS:-89-real}
jobs=${LLAMA_BUILD_JOBS:-4}
for tool in git cmake ninja g++ nvcc python3 tar; do
  command -v "$tool" >/dev/null || { echo "Missing build tool: $tool" >&2; exit 1; }
done
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid job count" >&2; exit 1; }
mkdir -p "$output"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git -C "$work" init -q source
git -C "$work/source" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$commit"
git -C "$work/source" checkout -q --detach FETCH_HEAD
test "$(git -C "$work/source" rev-parse HEAD)" = "$commit"
cmake -S "$work/source" -B "$work/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=OFF \
  -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
  -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$archs" -DGGML_CUDA_CCCL_VERSION=v3.4.3 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$work/build" --target llama-server -j "$jobs"
bundle="$work/llama-b13099"
mkdir -p "$bundle"
cp "$work/build/bin/llama-server" "$bundle/"
find "$work/build" -name '*.so*' \( -type f -o -type l \) -exec cp -P {} "$bundle/" \;
# Resolve CUDA dependencies from every backend; llama-server dynamically loads CUDA.
for library in "$bundle"/*.so*; do
  ldd "$library" 2>/dev/null | awk '/=> \// && /lib(cudart|cublas|cublasLt|gomp)\.so/ {print $3}'
done | sort -u | while IFS= read -r library; do cp -L "$library" "$bundle/"; done
cp "$work/source/LICENSE" "$bundle/"
LD_LIBRARY_PATH="$bundle${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$bundle/llama-server" --version
python3 - "$bundle/BUILD.json" "$commit" "$archs" <<'PY'
import json, platform, subprocess, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "engine": "llamacpp", "version": "b13099", "source_commit": sys.argv[2],
    "cuda_archs": sys.argv[3], "glibc_build": platform.libc_ver()[1],
    "nvcc": subprocess.check_output(["nvcc", "--version"], text=True),
    "verification": "CPU binary version smoke only; GPU/model validation pending",
}, indent=2) + "\n")
PY
name=llamacpp-b13099-colab-cuda.tar.gz
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 \
  -czf "$output/$name" -C "$work" llama-b13099
python3 - "$output/$name" <<'PY'
import hashlib, json, sys
from pathlib import Path
p = Path(sys.argv[1])
h = hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
(p.parent / "SHA256SUMS.txt").write_text(f"{h}  {p.name}\n")
(p.parent / "artifact.json").write_text(json.dumps({
    "filename": p.name, "sha256": h, "size": p.stat().st_size, "url": None,
    "promotion": "mirror-only object; review BUILD.json and register before serving",
}, indent=2) + "\n")
print(f"Built {p.name}; sha256={h}; bytes={p.stat().st_size}")
PY
