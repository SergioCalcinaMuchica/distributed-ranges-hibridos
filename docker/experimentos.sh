#!/usr/bin/env bash
# Experimentos del paper:  RONDA=r1 ./docker/run.sh ./docker/experimentos.sh
#   base : 1 proceso (núcleo P)              -> referencia del speedup
#   C1   : 16 procesos (8P+8E), uniforme     -> el problema
#   C2   : 8 procesos (solo P), uniforme     -> alternativa trivial
#   C3m  : 16 procesos, calibración colectiva con kernel de memoria (triad)
#   C3c  : 16 procesos, calibración colectiva con kernel de cómputo
#   C4   : 16 procesos, calibración individual (triad)
#   H4   : build original vs nuevo con pesos iguales
set -eo pipefail
source /opt/env-cpu.sh

N=${N:-134217728}           # 2^27 elementos, como en la réplica
REPS=${REPS:-5}
export DR_BENCH_ITERS=${DR_BENCH_ITERS:-20} DR_WEIGHTS_VERBOSE=1
RONDA=${RONDA:-r1}                 # repetición completa del experimento
OUT=/work/results/propuesta/$RONDA
mkdir -p "$OUT"
rm -f "$OUT/desbalance.csv" "$OUT/rank_times.csv" "$OUT/desbalance.log"

BENCH=/work/build-cpu/benchmarks/gbench/mp/mp-bench
ORIG=/work/build-cpu-original/benchmarks/gbench/mp/mp-bench
IMB=/work/analysis/desbalance
F='^(Stream_Triad|DotProduct|Reduce|Inclusive_Scan|BlackScholes|Compute)_DR/'
GB=(--benchmark_filter="$F" --benchmark_repetitions="$REPS"
    --benchmark_report_aggregates_only=true --vector-size "$N")

# run <nombre> <procesos> <DR_WEIGHTS> [kernel calibración] [binario] [medir desbalance]
run() {
  local name=$1 np=$2 w=$3 k=${4:-triad} bin=${5:-$BENCH} imb=${6:-yes}
  echo "== $name: $np procesos, DR_WEIGHTS=$w, kernel=$k, $(basename $(dirname $(dirname $(dirname $(dirname $bin)))))"
  DR_WEIGHTS=$w DR_CALIB_KERNEL=$k mpirun -n "$np" /work/docker/pin.sh "$bin" \
    "${GB[@]}" --benchmark_out="$OUT/$name.json" --benchmark_out_format=json \
    2>&1 | grep -E "DR_WEIGHTS|_median" || true
  if [ "$imb" = yes ]; then
    DR_WEIGHTS=$w DR_CALIB_KERNEL=$k mpirun -n "$np" /work/docker/pin.sh "$IMB" \
      "$N" 11 "$name" 2>&1 | grep -E "^CSV|^RANK|DR_WEIGHTS" > "$OUT/tmp.txt" || true
    grep "^CSV" "$OUT/tmp.txt" >> "$OUT/desbalance.csv" || true
    grep "^RANK" "$OUT/tmp.txt" >> "$OUT/rank_times.csv" || true
    grep "DR_WEIGHTS" "$OUT/tmp.txt" >> "$OUT/desbalance.log" || true
    rm -f "$OUT/tmp.txt"
  fi
}

run base 1  uniform
run C1   16 uniform
run C2   8  uniform
run C3m  16 calibrate            triad
run C3c  16 calibrate            compute
run C4   16 calibrate-individual triad
run H4orig 16 uniform triad "$ORIG" no
run H4eq   16 1       triad "$BENCH" no
echo "== fin"
