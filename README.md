# Reparto ponderado de datos en Distributed Ranges para procesadores híbridos

Este repositorio contiene dos trabajos sobre
[Distributed Ranges](https://github.com/oneapi-src/distributed-ranges)
(Brock et al., ICS '24):

1. **Réplica a escala** del paper original en un PC con un Intel Core i7-13700F
   y una NVIDIA RTX 4070 Ti.
2. **Propuesta:** el `distributed_vector` del runtime multiproceso (mhp/`mp`)
   reparte los datos según la velocidad medida de cada proceso, en lugar de en
   partes iguales, para aprovechar procesadores híbridos (núcleos P y E).

El short paper con la propuesta y sus resultados está en
[`paper/main.pdf`](paper/main.pdf).

## Resultado principal

Con 16 procesos (8 en núcleos P y 8 en núcleos E) y vectores de 2^27 elementos:

| | Reparto uniforme | Reparto ponderado |
|---|---|---|
| Kernel de cómputo | 345.5 ms | **149.7 ms (2.31× más rápido)** |
| Desbalance de carga λ (cómputo) | 58 % | **1.2 %** |

El reparto ponderado supera al uniforme en los seis benchmarks evaluados. Frente
a usar solo los 8 núcleos P, gana en cómputo (+15 %), pero no en los benchmarks
limitados por memoria. Ver el paper para el detalle.

## Estructura

| Carpeta | Contenido |
|---|---|
| `third_party/dr/` | Distributed Ranges con las modificaciones. El archivo original de cada archivo modificado se conserva como `*.orig` |
| `docker/` | Entorno (Dockerfile con oneAPI 2023.2 + DPC++ con CUDA) y scripts de compilación, experimentos y demostración |
| `analysis/` | Medidor de desbalance por proceso (`desbalance.cpp`) y scripts de gráficas |
| `tests/` | Prueba de correctitud del reparto ponderado (`weighted_smoke.cpp`) y diagnósticos |
| `results/` | Resultados en JSON/CSV: réplica (`mp-cpu`, `mp-gpu`) y propuesta (`propuesta/r1..r3`, `propuesta/escalado`) |
| `figures/` | Figuras y tablas de la réplica |
| `paper/` | Short paper en LaTeX (formato ACM) y sus figuras |

### Cambios principales a la biblioteca (`third_party/dr/include/dr/mp/`)

| Archivo | Cambio |
|---|---|
| `weights.hpp` (nuevo) | Cálculo de tamaños de segmento proporcionales a los pesos |
| `calibration.hpp` (nuevo) | Calibración colectiva/individual y variable de entorno `DR_WEIGHTS` |
| `containers/distributed_vector.hpp` | Segmentos de tamaño variable y búsqueda binaria del índice global |
| `containers/distribution.hpp` | Opciones `weights()` y `uniform()` |
| `containers/segment.hpp` | Comprobaciones con desplazamientos reales |
| `algorithms/sort.hpp` | Redistribución general con `MPI_Alltoallv` |
| `global.hpp` | Lectura de `DR_WEIGHTS` en `mp::init()` |

## Requisitos

- Linux con Docker y `nvidia-container-toolkit` (la GPU solo se usa en la réplica).
- ~25 GB libres para la imagen y las compilaciones.

## Cómo reproducir

```bash
# 1. Construir la imagen (oneAPI 2023.2, Intel MPI, DPC++ con backend CUDA)
docker build -t dr-replica:2023.2 docker

# 2. Compilar los benchmarks
./docker/run.sh "./docker/build.sh cpu"
./docker/run.sh "./docker/build.sh cuda"     # solo para la réplica en GPU

# 3a. Réplica del paper original
./docker/run.sh "./docker/bench.sh mp-cpu"
./docker/run.sh "./docker/bench.sh mp-gpu"

# 3b. Experimentos de la propuesta (cada ronda ~9 min; el paper usa 3 rondas)
for r in r1 r2 r3; do ./docker/run.sh "RONDA=$r ./docker/experimentos.sh"; done
./docker/run.sh ./docker/escalado.sh

# 4. Figuras del paper
./docker/run.sh "pip install --user matplotlib; python3 analysis/plot_paper.py"
```

Para que el build original sirva de comparación (hipótesis H4), los
experimentos esperan una copia de la compilación sin la propuesta en
`build-cpu-original/`.

### Demostración

```bash
./docker/run.sh ./docker/demo.sh                    # versión corta (~30 s)
./docker/run.sh 'PAPER=1 PASO=1 ./docker/demo.sh'   # igual que el paper (~7 min), paso a paso
```

### Usar el reparto ponderado

Sin cambiar el código, con una variable de entorno:

```bash
DR_WEIGHTS=calibrate DR_CALIB_KERNEL=compute mpirun -n 16 ./docker/pin.sh ./mi_programa
```

O explícitamente desde C++:

```cpp
auto w = dr::mp::calibrate_weights(dr::mp::calib_kernel::compute);
dr::mp::distributed_vector<float> a(n, dr::mp::distribution().weights(w));
```

`docker/pin.sh` fija cada proceso a un núcleo (primero los P, luego los E),
porque Intel MPI ignora su propia fijación dentro del contenedor.

## Licencia

Distributed Ranges es de Intel Corporation, con licencia BSD-3-Clause (ver
`third_party/dr/LICENSES`). Las modificaciones de este repositorio se
distribuyen bajo la misma licencia.
