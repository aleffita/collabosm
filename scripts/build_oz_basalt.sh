#!/usr/bin/env bash
# Disposable source and build directories on the owned Linux L4 VM only.
# Run after the reference build has finished. Never point this at a developer checkout.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
source_dir=/content/oz-source
build=/content/oz-build
kernels="$repo/src/collabosm/oz_h32"
evidence="$repo/docs/evidence"
pin=06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca
cd "$source_dir"
[[ "$(git rev-parse HEAD)" == "$pin" ]]
git apply --reverse --check "$evidence/basalt-ada-lone-prefill-2026-12-10.patch"
git apply --check "$evidence/basalt-ada-06fd7ec-oz-bridge.patch"
git apply --check "$evidence/basalt-ada-06fd7ec-iq4-dual.patch"
bin="$source_dir/bin/basalt"
[[ -x "$bin" ]]
save(){
    [[ ! -e "/content/oz-$1" ]]
    cp "$bin" "/content/oz-$1"
    sha256sum "/content/oz-$1"
    date -u
}
date -u
save control
g++ -std=c++17 -fPIC -O3 -c "$kernels/grid.cpp" -o /content/oz-grid.o
/usr/local/cuda/bin/nvcc -std=c++17 -arch=sm_89 -Xcompiler=-fPIC -O3 -c "$kernels/native.cu" -o /content/oz-native.o
cp "$kernels/bridge.hpp" src/models/qwen4exp/decode/oz_bridge.hpp
git apply "$evidence/basalt-ada-06fd7ec-oz-bridge.patch"
printf '\ntarget_sources(basalt PRIVATE /content/oz-grid.o /content/oz-native.o)\n' >> CMakeLists.txt
nice -n 12 cmake --build "$build" --target basalt -j3
save bridge
git apply "$evidence/basalt-ada-06fd7ec-iq4-dual.patch"
nice -n 12 cmake --build "$build" --target basalt -j3
save dual

cp "$kernels/windows.hpp" src/program/serve/oz_windows.hpp
git apply "$evidence/basalt-ada-06fd7ec-oz-windows.patch"
nice -n 12 cmake --build "$build" --target basalt -j3
save policy
