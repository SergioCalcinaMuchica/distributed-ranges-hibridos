# Resultados de la replicación escalada

## mp (mhp) en CPU: strong scaling, 2^27 elementos

Speedup = t(1 rank) / t(n ranks). `oneDPL` = oneDPL SYCL sobre toda la CPU (24 hilos).

| Benchmark | 1 rk | 2 rk | 4 rk | 8 rk | 12 rk | 16 rk | oneDPL CPU |
|---|---|---|---|---|---|---|---|
| Dot Product | 1.00 | 1.75 | 2.58 | 2.59 | 2.01 | 2.47 | 2.73 |
| Reduce | 1.00 | 1.69 | 1.92 | 2.09 | 2.04 | 2.22 | 1.92 |
| Inclusive Scan | 1.00 | 1.23 | 1.45 | 1.42 | 1.26 | 1.35 | 1.64 |
| Black Scholes | 1.00 | 1.19 | 1.24 | 1.07 | 1.20 | 1.24 | 0.25 |
| Stream Triad (GB/s) | 26.9 | 35.2 | 47.9 | 49.4 | 41.6 | 41.8 | – |

## mp (mhp) en una RTX 4070 Ti, 2^27 elementos

STREAM Copy (DR) = **377 GB/s** (pico teórico de la 4070 Ti: 504 GB/s).

| Benchmark | DR (GB/s) | oneDPL (GB/s) | DR/oneDPL | DR % STREAM | oneDPL % STREAM | DR 2 ranks (GB/s) |
|---|---|---|---|---|---|---|
| Dot Product | 317 | 315 | 1.01 | 84% | 84% | 230 |
| Reduce | 355 | 395 | 0.90 | 94% | 105% | 347 |
| Inclusive Scan | 188 | 189 | 1.00 | 50% | 50% | 154 |
