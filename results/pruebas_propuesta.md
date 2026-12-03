# Pruebas de correctitud de la propuesta (reparto ponderado en dr::mp)

Detalle completo: `logs/fase3.txt`. Fecha: 2026-11-27.

## Resumen

| Prueba | Resultado |
|---|---|
| `mp-tests` oficiales completos (269), sin pesos, 1–4 procesos | 269/269 en todos los casos: el reparto uniforme no cambió |
| `mp-tests` con pesos forzados (`DR_WEIGHTS`), 191 pruebas dentro del alcance, 1/2/3/4/8 procesos, pesos `4,1,2,1`, `1,4`, `5,1,…`, `calibrate` | 191/191 en 22 de 25 combinaciones; las 3 restantes fallan solo en pruebas que asumen la forma del reparto uniforme (abajo) |
| `tests/weighted_smoke.cpp` (iota, acceso por índice, escritura remota, reduce, zip, producto punto, for_each, transform, inclusive_scan, copy, sort), 1–16 procesos, pesos explícitos y calibrados | OK en todos los casos |

Fuera del alcance (78 pruebas excluidas al forzar pesos): halos, stencil,
sliding views, mdarray/mdspan y matrices dispersas. Estos contenedores piden
siempre el reparto uniforme (`distribution().uniform()`), así que funcionan
igual que antes cuando no se fuerza el peso globalmente.

## Pruebas que dependen de la forma del reparto (no son errores de la propuesta)

| Prueba | Por qué falla con pesos | Evidencia |
|---|---|---|
| `MpTests.DistributedVectorReference` | Avanza un iterador de segmento de `dv[1]` a `dv[2]`; supone que el segmento 0 tiene al menos 3 elementos | Falla también con el reparto **uniforme** y 8 procesos (n = 10, segmentos de 2) |
| `Alignment.Subrange` (pesos 5:1, 2 procesos) | Con segmentos [9, 1] el subrango queda con un único segmento; `aligned()` omite a propósito la comparación de tamaño del último segmento | Mismo comportamiento con reparto uniforme si el subrango termina en un borde de segmento |

Con el reparto uniforme y 8 procesos también fallan `Equals/0.Same` y
`ReduceMP/0.TransformReduce`, que la propuesta no toca (fallo previo del
repositorio con vectores de 10 elementos en 8 procesos).

## Cambios necesarios encontrados por las pruebas

1. `sort`: redistribuía los datos ordenados suponiendo ⌈n/p⌉ elementos por
   proceso y desplazando entre vecinos. Se reemplazó por una redistribución
   general con `MPI_Alltoallv` hacia el tamaño real de cada segmento.
2. Matrices (`distributed_mdarray`, CSR): piden siempre reparto uniforme.
