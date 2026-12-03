// Desbalance entre procesos: lambda = (L_max / L_avg - 1) * 100.
// Uso: mpirun -n P ./desbalance [elementos] [repeticiones] [etiqueta]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include <dr/mp.hpp>

namespace mp = dr::mp;
using T = float;

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  mp::init(); // aquí se leen DR_WEIGHTS / DR_CALIB_KERNEL
  const int rank = int(mp::rank()), size = int(mp::nprocs());
  const std::size_t n = argc > 1 ? std::stoull(argv[1]) : (1ull << 27);
  const int reps = argc > 2 ? std::stoi(argv[2]) : 11;
  const std::string label = argc > 3 ? argv[3] : "sin-etiqueta";

  mp::distributed_vector<T> a(n, T(0)), b(n, T(1)), c(n, T(2));
  auto local_ptr = [](auto &dv) {
    auto segs = mp::local_segments(dv);
    auto s = *rng::begin(segs);
    return &*rng::begin(s);
  };
  T *pa = local_ptr(a), *pb = local_ptr(b), *pc = local_ptr(c);
  const std::size_t nl = [&] {
    auto segs = mp::local_segments(a);
    return std::size_t(rng::distance(*rng::begin(segs)));
  }();

  volatile double sink = 0;
  struct K {
    const char *name;
    std::function<void()> run;
  };
  std::vector<K> kernels = {
      {"triad", [&] { for (std::size_t i = 0; i < nl; i++) pa[i] = pb[i] + T(3) * pc[i]; }},
      {"reduce", [&] { double s = 0; for (std::size_t i = 0; i < nl; i++) s += pb[i]; sink = sink + s; }},
      {"compute", [&] {
         for (std::size_t i = 0; i < nl; i++) {
           T y = pb[i];
           for (int k = 0; k < 64; k++) y = std::fma(y, T(0.9999), T(0.0001));
           pa[i] = y;
         }
       }},
  };

  // tamaño del segmento de cada proceso
  std::vector<unsigned long long> seg(size);
  unsigned long long mine_n = nl;
  MPI_Gather(&mine_n, 1, MPI_UNSIGNED_LONG_LONG, seg.data(), 1,
             MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("etiqueta=%s procesos=%d elementos=%zu ponderado=%d\n",
                label.c_str(), size, n, int(a.weighted()));
    std::printf("segmentos:");
    for (auto s : seg)
      std::printf(" %llu", s);
    std::printf("\n");
  }

  for (auto &k : kernels) {
    k.run(); // calentamiento
    std::vector<double> local, total;
    for (int r = 0; r < reps; r++) {
      MPI_Barrier(MPI_COMM_WORLD);
      double t0 = MPI_Wtime();
      k.run();
      double t1 = MPI_Wtime();
      MPI_Barrier(MPI_COMM_WORLD);
      double t2 = MPI_Wtime();
      local.push_back(t1 - t0);
      total.push_back(t2 - t0);
    }
    double L = median(local) * 1e3, tot = median(total) * 1e3, tot_max = 0;
    std::vector<double> all(size);
    MPI_Gather(&L, 1, MPI_DOUBLE, all.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Reduce(&tot, &tot_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
      double lmax = *std::max_element(all.begin(), all.end());
      double lavg = 0;
      for (double x : all)
        lavg += x / size;
      double lambda = 100.0 * (lmax / lavg - 1.0);
      std::printf("CSV,%s,%d,%s,%.2f,%.3f,%.3f,%.3f\n", label.c_str(), size,
                  k.name, lambda, tot_max, lmax, lavg);
      for (int r = 0; r < size; r++)
        std::printf("RANK,%s,%s,%d,%llu,%.3f\n", label.c_str(), k.name, r,
                    seg[r], all[r]);
    }
  }
  mp::finalize();
  MPI_Finalize();
}
