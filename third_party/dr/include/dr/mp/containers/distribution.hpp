// SPDX-FileCopyrightText: Intel Corporation
//
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <vector>

#include <dr/mp/halo.hpp>
#include <dr/mp/weights.hpp>

namespace dr::mp {

struct distribution {
public:
  distribution &halo(std::size_t radius) {
    halo_bounds_.prev = radius;
    halo_bounds_.next = radius;
    return *this;
  }

  distribution &halo(std::size_t prev, std::size_t next) {
    halo_bounds_.prev = prev;
    halo_bounds_.next = next;
    return *this;
  }

  auto halo() const { return halo_bounds_; }

  distribution &periodic(bool periodic) {
    halo_bounds_.periodic = periodic;
    return *this;
  }

  auto periodic() const { return halo_bounds_.periodic; }

  distribution &granularity(std::size_t size) {
    granularity_ = size;
    return *this;
  }

  auto granularity() const { return granularity_; }

  // un peso por rank; vacío = reparto uniforme
  distribution &weights(std::vector<double> w) {
    weights_ = std::move(w);
    return *this;
  }

  const std::vector<double> &weights() const { return weights_; }

  // fuerza el reparto uniforme (lo usan las matrices)
  distribution &uniform() {
    force_uniform_ = true;
    return *this;
  }

  bool force_uniform() const { return force_uniform_; }

private:
  halo_bounds halo_bounds_;
  std::size_t granularity_ = 1;
  std::vector<double> weights_;
  bool force_uniform_ = false;
};


} // namespace dr::mp
