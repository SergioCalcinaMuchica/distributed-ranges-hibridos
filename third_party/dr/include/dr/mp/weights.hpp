// SPDX-FileCopyrightText: Intel Corporation
//
// SPDX-License-Identifier: BSD-3-Clause

// Tamaños de segmento proporcionales a un peso por proceso.

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <numeric>
#include <vector>

namespace dr::mp {

namespace __detail {

// pesos por defecto de los vectores creados sin pesos
inline std::vector<double> &default_weights() {
  static std::vector<double> w;
  return w;
}

// r_i = N * w_i / sum(w), en múltiplos de gran y con mínimo gran.
// Devuelve vacío si no alcanza para todos.
inline std::vector<std::size_t>
weighted_sizes(std::size_t size, std::size_t gran,
               const std::vector<double> &w) {
  const std::size_t p = w.size();
  const std::size_t units = size / gran;
  if (p == 0 || units < p) {
    return {};
  }
  const double total = std::accumulate(w.begin(), w.end(), 0.0);
  assert(total > 0);

  std::vector<std::size_t> n(p);
  std::size_t assigned = 0;
  for (std::size_t i = 0; i < p; i++) {
    assert(w[i] > 0);
    n[i] = std::max<std::size_t>(
        1, static_cast<std::size_t>(units * (w[i] / total)));
    assigned += n[i];
  }

  // del más rápido al más lento
  std::vector<std::size_t> order(p);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](auto a, auto b) { return w[a] > w[b]; });

  // lo que sobra va a los más rápidos
  for (std::size_t k = 0; assigned < units; k = (k + 1) % p) {
    n[order[k]]++;
    assigned++;
  }
  // el exceso se quita a los más lentos
  for (std::size_t k = p; assigned > units;) {
    k = (k == 0 ? p : k) - 1;
    if (n[order[k]] > 1) {
      n[order[k]]--;
      assigned--;
    }
  }

  for (auto &x : n) {
    x *= gran;
  }
  n.back() += size - units * gran;
  return n;
}

} // namespace __detail

} // namespace dr::mp
