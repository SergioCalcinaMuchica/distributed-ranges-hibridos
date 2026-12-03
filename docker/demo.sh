#!/usr/bin/env bash
#   ./docker/run.sh ./docker/demo.sh            -> versión corta
#   ./docker/run.sh 'PAPER=1 ./docker/demo.sh'  -> igual que el paper
#   PASO=1 -> espera Enter entre pasos
set -eo pipefail
source /opt/env-cpu.sh >/dev/null 2>&1
cd /work
B=build-cpu/benchmarks/gbench/mp/mp-bench
T=build-cpu/test/gtest/mp/mp-tests
PAUSA=${PAUSA:-2}   # segundos de pausa tras cada título

titulo() {
  if [ "${PASO:-0}" = 1 ] && [ -n "$YA" ]; then
    read -r -p "   [Enter para continuar] " _
  fi
  YA=1
  echo
  echo "================================================================"
  echo "  $1"
  echo "================================================================"
  sleep "$PAUSA"
}

tabla() {
  awk -F, -v k="$1" '
    /^RANK/ && $3==k { r=$4; tipo=(r<8)?"P":"E"; printf "   proceso %2d (núcleo %s): %8s elementos  %8.1f ms\n", r, tipo, $5, $6 }
    /^CSV/ && $4==k  { res = sprintf("   -> tiempo total %.1f ms, desbalance lambda = %.1f %%", $6, $5) }
    END { print res }'
}

titulo "1. Equipo: procesador híbrido (8 núcleos P + 8 núcleos E)"
lscpu | grep -E "Model name|^CPU\(s\)"
echo "   CPUs 0,2,...,14 = un hilo por núcleo P;  CPUs 16-23 = núcleos E"

titulo "2. Cambios a la biblioteca Distributed Ranges"
echo "   Archivos nuevos:"
for f in weights.hpp calibration.hpp; do echo "   dr/mp/$f"; done
echo "   Archivos modificados (el original se conserva como .orig):"
find third_party/dr/include/dr/mp -name "*.orig" | sed 's#third_party/dr/include/##; s#\.orig$##' | sort | sed 's/^/   /'
echo
echo "   Ejemplo: búsqueda binaria del segmento (distributed_vector.hpp):"
grep -n -A10 "std::pair<std::size_t, std::size_t> locate" \
  third_party/dr/include/dr/mp/containers/distributed_vector.hpp | sed 's/^/   /'

titulo "3. Correctitud: pruebas oficiales de mp (sin pesos y con pesos)"
echo "   Sin pesos, 4 procesos:"
mpirun -n 4 $T 2>&1 | grep -aoE "PASSED  \] [0-9]+ tests" | head -1 | sed 's/^/   /'
echo "   Con pesos desiguales 4:1:2:1, 4 procesos (pruebas dentro del alcance):"
DR_WEIGHTS=4,1,2,1 mpirun -n 4 ./docker/pin.sh $T \
  --gtest_filter="-*Slide*:*Halo*:*halo*:*Stencil*:*Mdarray*:*Mdspan*:*Submdspan*:*Wave*:*Sparse*:*Gemv*:*Mdstar*" \
  2>&1 | grep -aoE "PASSED  \] [0-9]+ tests" | head -1 | sed 's/^/   /'
echo "   Prueba propia (iota, reduce, zip, scan, copy, sort) con 16 procesos calibrados:"
DR_WEIGHTS=calibrate mpirun -n 16 ./docker/pin.sh tests/weighted_smoke env 2>&1 \
  | grep -E "OK \(|FALLO" | sed 's/^/   /'

if [ "${PAPER:-0}" = 1 ]; then
  N=134217728   # 2^27 elementos, como en el paper
else
  N=67108864    # 2^26 elementos: estable y rápido para la demo
fi

titulo "4. Reparto UNIFORME (como hoy): tiempo de cada proceso, kernel de cómputo"
mpirun -n 16 ./docker/pin.sh analysis/desbalance $N 11 uniforme 2>&1 \
  | tee /tmp/demo_unif.txt | tabla compute

titulo "5. Reparto PONDERADO (la propuesta): calibración y tiempo de cada proceso"
DR_WEIGHTS=calibrate DR_CALIB_KERNEL=compute DR_WEIGHTS_VERBOSE=1 \
  mpirun -n 16 ./docker/pin.sh analysis/desbalance $N 11 ponderado 2>&1 \
  | tee /tmp/demo_pond.txt | grep "DR_WEIGHTS" | sed 's/^/   /'
tabla compute < /tmp/demo_pond.txt

if [ "${PAPER:-0}" = 1 ]; then
  titulo "5b. Memoria (triad): uniforme vs ponderado con calibración individual (C4)"
  echo "   Reparto uniforme:"
  tabla triad < /tmp/demo_unif.txt
  echo
  echo "   Reparto ponderado (calibración individual):"
  DR_WEIGHTS=calibrate-individual DR_WEIGHTS_VERBOSE=1 \
    mpirun -n 16 ./docker/pin.sh analysis/desbalance $N 11 c4 2>&1 \
    | tee /tmp/demo_c4.txt | grep "DR_WEIGHTS" | sed 's/^/   /'
  tabla triad < /tmp/demo_c4.txt

  titulo "6. Cuadro 1 del paper: 6 benchmarks x 6 configuraciones (20 iter x 5 rep, mediana)"
  F='^(Stream_Triad|DotProduct|Reduce|Inclusive_Scan|BlackScholes|Compute)_DR/'
  bench() {
    local name=$1 np=$2 w=$3 k=$4
    echo "   corriendo $name ($np procesos, DR_WEIGHTS=$w${k:+, kernel $k}) ..."
    DR_BENCH_ITERS=20 DR_WEIGHTS=$w DR_CALIB_KERNEL=${k:-triad} mpirun -n $np ./docker/pin.sh $B \
      --vector-size $N --benchmark_filter="$F" --benchmark_repetitions=5 \
      --benchmark_report_aggregates_only=true \
      --benchmark_out=/tmp/demo_$name.json --benchmark_out_format=json >/dev/null 2>&1
  }
  bench base 1  uniform
  bench C1   16 uniform
  bench C2   8  uniform
  bench C3   16 calibrate            triad
  bench C3p  16 calibrate            compute
  bench C4   16 calibrate-individual triad
  python3 - <<'PY'
import json
cfgs = [("base", "1 proc."), ("C1", "C1"), ("C2", "C2"), ("C3", "C3"), ("C3p", "C3'"), ("C4", "C4")]
names = [("Stream_Triad", "Stream Triad"), ("DotProduct", "Dot Product"), ("Reduce", "Reduce"),
         ("Inclusive_Scan", "Inclusive Scan"), ("BlackScholes", "Black Scholes"), ("Compute", "Cómputo")]
t = {}
for c, _ in cfgs:
    for b in json.load(open(f"/tmp/demo_{c}.json"))["benchmarks"]:
        if b.get("aggregate_name") == "median":
            t[(c, b["name"].split("/")[0].removesuffix("_DR"))] = b["real_time"]
print()
print("   Tiempo por iteración (ms), mediana de 5 repeticiones; * = el menor de la fila")
print("   " + f"{'Benchmark':<16}" + "".join(f"{lab:>10}" for _, lab in cfgs))
for k, lab in names:
    row = [t.get((c, k)) for c, _ in cfgs]
    best = min(v for v in row[1:] if v)
    cells = "".join(f"{v:>9.1f}{'*' if v == best else ' '}" for v in row)
    print(f"   {lab:<16}{cells}")
c1, c3p = t[("C1", "Compute")], t[("C3p", "Compute")]
print(f"\n   Cómputo: el ponderado (C3') es {c1 / c3p:.2f} veces más rápido que el uniforme (C1)")
PY
else
  titulo "6. Benchmark de cómputo (2^27 elementos): C2 vs C1 vs C3'"
  run() {
    local lab=$1 np=$2 w=$3
    DR_BENCH_ITERS=10 DR_WEIGHTS=$w DR_CALIB_KERNEL=compute mpirun -n $np ./docker/pin.sh $B \
      --vector-size 134217728 --benchmark_filter='^Compute_DR/' 2>&1 \
      | awk -v l="$lab" '/^Compute_DR/ { printf "   %-38s %8.1f ms\n", l, $2 }'
  }
  run "C2: 8 procesos, solo núcleos P"        8  uniform
  run "C1: 16 procesos, reparto uniforme"     16 uniform
  run "C3': 16 procesos, reparto ponderado"   16 calibrate
fi

titulo "Fin de la demostración"
