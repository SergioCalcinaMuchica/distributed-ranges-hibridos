#!/usr/bin/env bash
# Compila los benchmarks.
#   ./docker/build.sh cpu   -> build-cpu  (icpx 2023.2.1: mp-bench + sp-bench sobre CPU)
#   ./docker/build.sh cuda  -> build-cuda (DPC++ + CUDA sm_89: mp-bench en la 4070 Ti)
set -eo pipefail   # sin -u: setvars.sh de oneAPI usa variables sin definir
MODE=${1:-cpu}
SRC=/work/third_party/dr
JOBS=${JOBS:-12}   # cada TU de SYCL usa varios GB de RAM; no subir mucho con 30 GB

case "$MODE" in
  cpu)
    source /opt/env-cpu.sh
    cmake -S "$SRC" -B /work/build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build /work/build-cpu -j "$JOBS" --target mp-bench sp-bench
    ;;
  cuda)
    source /opt/env-cuda.sh
    cmake -S "$SRC" -B /work/build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
          -DENABLE_SYCL=ON -DENABLE_CUDA=ON \
          -DCMAKE_CXX_FLAGS="-Xsycl-target-backend=nvptx64-nvidia-cuda --cuda-gpu-arch=sm_89 -isystem /opt/intel/oneapi/compiler/2023.2.1/linux/compiler/include"
    cmake --build /work/build-cuda -j "$JOBS" --target mp-bench
    ;;
  *) echo "uso: $0 cpu|cuda" >&2; exit 1 ;;
esac
