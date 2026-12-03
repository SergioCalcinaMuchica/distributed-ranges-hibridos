#!/usr/bin/env bash
# Benchmarks de la réplica.
#   ./docker/bench.sh mp-cpu   -> strong scaling mp en CPU, 1..16 ranks MPI
#   ./docker/bench.sh mp-gpu   -> mp en la 4070 Ti vs oneDPL (equivalente a Tabla 2)
#   ./docker/bench.sh sp-cpu   -> sp en CPU (prueba funcional, dispositivos lógicos)
# Resultados JSON en results/<experimento>/
set -eo pipefail   # sin -u: setvars.sh de oneAPI usa variables sin definir
EXP=${1:?uso: $0 mp-cpu|mp-gpu|sp-cpu}
N=${N:-134217728}          # 2^27 elementos (el paper usa 2e9; no cabe en 12 GB / 30 GB)
REPS=${REPS:-5}            # repeticiones de google-benchmark (mediana)
# iteraciones fijas (ver dr_bench.hpp)
export DR_BENCH_ITERS=${DR_BENCH_ITERS:-20}
OUT=/work/results/$EXP; mkdir -p "$OUT"

# benchmarks de la Fig. 2 + referencia oneDPL
FILTER='^(DotProduct|Reduce|Inclusive_Scan|BlackScholes)_(DR|Reference)/|^Stream_(Triad|Copy)_(DR|Reference)/'
GB=(--benchmark_filter="$FILTER" --benchmark_repetitions="$REPS"
    --benchmark_report_aggregates_only=true --benchmark_counters_tabular=true
    --vector-size "$N")

# i7-13700F: CPUs 0,2,..,14 = un hilo por núcleo P; 16-23 = núcleos E.
export I_MPI_PIN_PROCESSOR_LIST=0,2,4,6,8,10,12,14,16,17,18,19,20,21,22,23

case "$EXP" in
  mp-cpu)
    source /opt/env-cpu.sh
    export ONEAPI_DEVICE_SELECTOR=opencl:cpu
    # referencia: oneDPL en toda la CPU
    echo "== baseline oneDPL CPU"
    /work/build-cpu/benchmarks/gbench/mp/mp-bench "${GB[@]}" \
      --benchmark_filter='^(DotProduct|Reduce|Inclusive_Scan|BlackScholes)_Reference/' \
      --benchmark_out="$OUT/onedpl.json" --benchmark_out_format=json
    for np in ${RANKS:-1 2 4 8 12 16}; do
      echo "== mp CPU, $np ranks"
      mpirun -n "$np" /work/build-cpu/benchmarks/gbench/mp/mp-bench "${GB[@]}" \
        --benchmark_filter='^(DotProduct|Reduce|Inclusive_Scan|BlackScholes)_DR/|^Stream_(Triad|Copy)_DR/' \
        --benchmark_out="$OUT/np$np.json" --benchmark_out_format=json
    done ;;
  mp-gpu)
    source /opt/env-cuda.sh
    export ONEAPI_DEVICE_SELECTOR=cuda:gpu
    for np in ${RANKS:-1 2}; do   # >1 rank = varios procesos compartiendo la misma GPU
      echo "== mp GPU, $np ranks"
      mpirun -n "$np" /work/build-cuda/benchmarks/gbench/mp/mp-bench "${GB[@]}" \
        --sycl --device-memory \
        --benchmark_out="$OUT/np$np.json" --benchmark_out_format=json
    done ;;
  sp-cpu)
    source /opt/env-cpu.sh
    export ONEAPI_DEVICE_SELECTOR=opencl:cpu
    for d in ${DEVS:-1 2 4}; do
      echo "== sp CPU, $d dispositivos lógicos"
      /work/build-cpu/benchmarks/gbench/sp/sp-bench "${GB[@]}" -d "$d" \
        --benchmark_out="$OUT/d$d.json" --benchmark_out_format=json
    done ;;
  *) echo "experimento desconocido: $EXP" >&2; exit 1 ;;
esac
