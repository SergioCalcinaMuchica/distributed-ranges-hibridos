#!/usr/bin/env bash
# Fija cada proceso MPI a un núcleo (Intel MPI no lo hace en el contenedor).
#   mpirun -n P ./docker/pin.sh ./programa args...
# PIN_LIST: CPUs por rank (por defecto, 8 núcleos P y luego 8 E).
PIN_LIST=${PIN_LIST:-0,2,4,6,8,10,12,14,16,17,18,19,20,21,22,23}
IFS=, read -ra CPUS <<< "$PIN_LIST"
R=${MPI_LOCALRANKID:-${PMI_RANK:-0}}
exec taskset -c "${CPUS[$((R % ${#CPUS[@]}))]}" "$@"
