#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CUDA_ROOT="${CUDA_TOOLKIT_ROOT:-/usr/local/cuda}"
CUDA_MAJOR="${CPROF_CUDA_MAJOR:-12}"

cmake -S . -B build -DCUDA_TOOLKIT_ROOT="$CUDA_ROOT" -DCPROF_CUDA_MAJOR="$CUDA_MAJOR"
cmake --build build -j"$(nproc)"
cargo build --release
cp -f "build/libcprof_cupti_cuda${CUDA_MAJOR}.so" target/release/
echo "Built target/release/cprof and target/release/libcprof_cupti_cuda${CUDA_MAJOR}.so"
