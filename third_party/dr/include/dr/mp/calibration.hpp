// SPDX-FileCopyrightText: Intel Corporation
//
// SPDX-License-Identifier: BSD-3-Clause

// Calibración de la velocidad de cada proceso: w_i = 1 / t_i.

#pragma once

#include <algorithm>
#include <cmath>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include <mpi.h>

#include <dr/mp/weights.hpp>

namespace dr::mp {

enum class calib_kernel {
  triad,  // a = b + 3c (memoria)
  compute // 64 FMA por elemento (cómputo)
};

enum class calib_mode {
  collective, // todos a la vez
  individual  // uno a la vez
};

namespace __detail {

inline double calib_median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

inline double calib_run(calib_kernel k, std::vector<float> &a,
                        const std::vector<float> &b,
                        const std::vector<float> &c) {
  const std::size_t n = a.size();
  double t0 = MPI_Wtime();
  if (k == calib_kernel::triad) {
    for (std::size_t i = 0; i < n; i++)
      a[i] = b[i] + 3.0f * c[i];
  } else {
    for (std::size_t i = 0; i < n; i++) {
      float y = b[i];
      for (int r = 0; r < 64; r++)
        y = std::fma(y, 0.9999f, 0.0001f);
      a[i] = y;
    }
  }
  double t1 = MPI_Wtime();
  volatile float sink = a[n / 2];
  (void)sink;
  return t1 - t0;
}

} // namespace __detail

// Colectiva. Devuelve w_i = 1 / mediana(t_i).
inline std::vector<double>
calibrate_weights(calib_kernel kernel = calib_kernel::triad,
                  calib_mode mode = calib_mode::collective,
                  std::size_t elements = 0, int reps = 7) {
  MPI_Comm comm = MPI_COMM_WORLD;
  int rank = 0, size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  if (elements == 0)
    elements = kernel == calib_kernel::triad ? (4u << 20) : (1u << 20);

  std::vector<float> a(elements, 0.0f), b(elements, 1.0f), c(elements, 2.0f);
  __detail::calib_run(kernel, a, b, c); // calentamiento

  std::vector<double> times;
  for (int r = 0; r < reps; r++) {
    if (mode == calib_mode::collective) {
      MPI_Barrier(comm);
      times.push_back(__detail::calib_run(kernel, a, b, c));
    } else {
      for (int who = 0; who < size; who++) {
        MPI_Barrier(comm);
        if (who == rank)
          times.push_back(__detail::calib_run(kernel, a, b, c));
      }
    }
  }
  MPI_Barrier(comm);

  double mine = __detail::calib_median(times);
  std::vector<double> all(size);
  MPI_Allgather(&mine, 1, MPI_DOUBLE, all.data(), 1, MPI_DOUBLE, comm);

  std::vector<double> w(size);
  for (int i = 0; i < size; i++)
    w[i] = 1.0 / all[i];
  return w;
}

// vacío = reparto uniforme
inline void set_default_weights(std::vector<double> w) {
  __detail::default_weights() = std::move(w);
}

inline const std::vector<double> &default_weights() {
  return __detail::default_weights();
}

namespace __detail {

inline double &calib_seconds() {
  static double s = 0;
  return s;
}

// DR_WEIGHTS: uniform | calibrate | calibrate-individual | lista "3,1,..."
// DR_CALIB_KERNEL: triad | compute
inline void weights_from_env() {
  const char *env = std::getenv("DR_WEIGHTS");
  if (env == nullptr)
    return;
  std::string v(env);
  if (v.empty() || v == "uniform") {
    default_weights().clear();
    return;
  }

  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  std::vector<double> w;
  if (v == "calibrate" || v == "calibrate-individual") {
    const char *k = std::getenv("DR_CALIB_KERNEL");
    auto kernel = (k && std::string(k) == "compute") ? calib_kernel::compute
                                                     : calib_kernel::triad;
    auto mode = v == "calibrate" ? calib_mode::collective
                                 : calib_mode::individual;
    double t0 = MPI_Wtime();
    w = calibrate_weights(kernel, mode);
    calib_seconds() = MPI_Wtime() - t0;
  } else {
    std::stringstream ss(v);
    std::string item;
    while (std::getline(ss, item, ','))
      w.push_back(std::stod(item));
    const std::size_t given = w.size();
    assert(given > 0 && "DR_WEIGHTS sin valores");
    for (std::size_t i = given; i < std::size_t(size); i++)
      w.push_back(w[i % given]);
    w.resize(size);
  }
  default_weights() = w;

  const char *verbose = std::getenv("DR_WEIGHTS_VERBOSE");
  if (rank == 0 && verbose && std::string(verbose) == "1") {
    double total = 0;
    for (auto x : w)
      total += x;
    std::printf("DR_WEIGHTS=%s, calibración %.1f ms, parte de cada proceso:",
                v.c_str(), 1e3 * calib_seconds());
    for (auto x : w)
      std::printf(" %.3f", x / total);
    std::printf("\n");
  }
}

} // namespace __detail

} // namespace dr::mp
