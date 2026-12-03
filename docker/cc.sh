#!/usr/bin/env bash
# Compila un programa suelto contra los headers de dr::mp (build CPU).
#   ./docker/cc.sh fuente.cpp salida [flags extra]
set -eo pipefail
source /opt/env-cpu.sh
SRC=$1; OUT=$2; shift 2
D=/work/build-cpu/_deps
mpiicpc -cxx=icpx -fsycl -O3 -march=native -std=c++20 -fopenmp-simd \
  -D_GLIBCXX_USE_TBB_PAR_BACKEND=0 -DDR_FORMAT \
  -I/work/third_party/dr/include -I/work/third_party/dr/include/vendor \
  -I$D/range-v3-src/include -I$D/mdspan-src/include \
  -I$D/cpp-format-src/include -I$D/dpl-src/include \
  -Wno-tautological-constant-compare "$@" "$SRC" $D/cpp-format-build/libfmt.a -o "$OUT"
