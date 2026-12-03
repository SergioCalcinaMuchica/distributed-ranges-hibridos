// SPDX-FileCopyrightText: Intel Corporation
//
// SPDX-License-Identifier: BSD-3-Clause

// Benchmark limitado por cómputo: 64 FMA por elemento.

#include "../common/dr_bench.hpp"

#include <cmath>

using T = float;

static void Compute_DR(benchmark::State &state) {
  xp::distributed_vector<T> a(default_vector_size, T(1));
  Stats stats(state, sizeof(T) * default_vector_size,
              sizeof(T) * default_vector_size, 2 * 64 * default_vector_size);
  for (auto _ : state) {
    for (std::size_t i = 0; i < default_repetitions; i++) {
      stats.rep();
      xp::for_each(a, [](auto &x) {
        T y = x;
        for (int k = 0; k < 64; k++)
          y = std::fma(y, T(0.9999), T(0.0001));
        x = y;
      });
    }
  }
  // con x = 1 el resultado debe seguir en 1
  if (check_results && comm_rank == 0) {
    T v = a[default_vector_size / 2];
    if (std::abs(v - T(1)) > T(1e-3)) {
      fmt::print("Compute_DR mismatch: {}\n", v);
      exit(1);
    }
  }
}

DR_BENCHMARK(Compute_DR);
