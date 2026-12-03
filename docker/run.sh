#!/usr/bin/env bash
# Abre el contenedor con la GPU y el proyecto montado en /work.
#   ./docker/run.sh                      -> shell interactivo
#   ./docker/run.sh ./docker/build.sh cpu -> ejecuta un comando
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=dr-replica:2023.2

if ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
  docker build -t "$IMAGE" "$ROOT/docker"
fi

TTY=(); [ -t 0 ] && TTY=(-it)
exec docker run --rm "${TTY[@]}" --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -u "$(id -u):$(id -g)" -e HOME=/work/.home \
  -v "$ROOT":/work -w /work \
  "$IMAGE" bash -lc "${*:-bash}"
