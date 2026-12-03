#!/usr/bin/env bash
# Escalado 1..16 procesos, uniforme vs ponderado.
# Dentro del contenedor:  ./docker/run.sh ./docker/escalado.sh
set -eo pipefail
source /opt/env-cpu.sh
export DR_BENCH_ITERS=${DR_BENCH_ITERS:-20}
OUT=/work/results/propuesta/escalado
mkdir -p "$OUT"
BENCH=/work/build-cpu/benchmarks/gbench/mp/mp-bench
F='^(Stream_Triad|DotProduct|Compute)_DR/'
for np in 1 2 4 6 8 10 12 14 16; do
  for w in uniform calibrate; do
    echo "== np=$np DR_WEIGHTS=$w"
    DR_WEIGHTS=$w DR_CALIB_KERNEL=compute mpirun -n $np /work/docker/pin.sh "$BENCH" \
      --benchmark_filter="$F" --benchmark_repetitions=3 \
      --benchmark_report_aggregates_only=true --vector-size 134217728 \
      --benchmark_out="$OUT/${w}_np$np.json" --benchmark_out_format=json \
      2>&1 | grep -E "_median" || true
  done
done
echo "== fin"
