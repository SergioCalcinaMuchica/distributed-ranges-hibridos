// Prueba de distributed_vector con segmentos ponderados.
// mpirun -n 4 ./weighted_smoke [env]
#include <cstdio>
#include <numeric>
#include <string>

#include <dr/mp.hpp>

namespace mp = dr::mp;

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  mp::init();
  const auto p = mp::nprocs();
  const auto me = mp::rank();
  int fails = 0;
  // fence para que nadie escriba mientras otro lee
  auto check = [&](bool ok, const char *what) {
    if (!ok) {
      fails++;
      std::printf("[rank %zu] FALLA: %s\n", me, what);
    }
    mp::fence();
  };

  // pesos desiguales: el proceso 0 pesa el triple que los demás
  std::vector<double> w(p, 1.0);
  w[0] = 3.0;
  const std::size_t n = 1003; // no divisible a propósito

  // env: pesos desde DR_WEIGHTS
  const bool env = argc > 1 && std::string(argv[1]) == "env";
  auto dist = env ? mp::distribution() : mp::distribution().weights(w);
  mp::distributed_vector<long> a(n, dist);
  mp::distributed_vector<long> b(n, dist);
  check(a.weighted() || p == 1, "el vector debería estar ponderado");

  // tamaños de segmento y desplazamientos
  std::size_t total = 0;
  for (std::size_t s = 0; s < rng::size(a.segments()); s++) {
    auto sz = rng::size(a.segments()[s]);
    check(a.get_segment_offset(s) == total, "desplazamiento");
    total += sz;
    if (me == 0)
      std::printf("segmento %zu: %zu elementos\n", s, sz);
  }
  check(total == n, "la suma de segmentos debe ser n");

  // iota + acceso por índice global
  mp::iota(a, 0);
  mp::fill(b, 2);
  check(long(a[0]) == 0, "a[0]");
  check(long(a[n / 2]) == long(n / 2), "a[n/2]");
  check(long(a[n - 1]) == long(n - 1), "a[n-1]");

  // reduce
  long sum = mp::reduce(a);
  check(sum == long(n * (n - 1) / 2), "reduce");

  // zip + transform (producto punto)
  auto mul = [](auto v) {
    auto [x, y] = v;
    return x * y;
  };
  long dot = mp::reduce(mp::views::zip(a, b) | mp::views::transform(mul));
  check(dot == long(n * (n - 1)), "producto punto");

  // escritura remota
  if (me == 0)
    a[n - 1] = -5;
  mp::fence();
  check(long(a[n - 1]) == -5, "escritura remota");
  mp::fence(); // todos leyeron antes de volver a escribir
  if (me == 0)
    a[n - 1] = long(n - 1);
  mp::fence();

  // for_each: a[i] = 2 i
  mp::for_each(a, [](auto &x) { x *= 2; });
  check(long(a[7]) == 14, "for_each");

  // transform: c = a + b
  mp::distributed_vector<long> c(n, dist);
  mp::transform(mp::views::zip(a, b), c.begin(), [](auto v) {
    auto [x, y] = v;
    return x + y;
  });
  check(long(c[10]) == 22, "transform");

  // inclusive_scan sobre unos: resultado i + 1
  mp::fill(b, 1);
  mp::inclusive_scan(b, c);
  mp::fence();
  {
    long c0 = c[0], c1 = c[n / 3], c2 = c[n - 1];
    bool ok = c0 == 1 && c1 == long(n / 3 + 1) && c2 == long(n);
    if (!ok)
      std::printf("[rank %zu] scan: c[0]=%ld c[n/3]=%ld c[n-1]=%ld\n", me, c0,
                  c1, c2);
    check(ok, "inclusive_scan");
  }

  // copy de un vector distribuido a otro
  mp::copy(a, c.begin());
  mp::fence();
  {
    long v = c[n - 2];
    if (v != long(2 * (n - 2)))
      std::printf("[rank %zu] copy: c[n-2]=%ld (esperado %ld)\n", me, v,
                  long(2 * (n - 2)));
    check(v == long(2 * (n - 2)), "copy");
  }

  // sort descendente -> ascendente
  mp::for_each(mp::views::enumerate(c), [](auto v) {
    auto &&[i, x] = v;
    x = 1000000 - i;
  });
  mp::sort(c);
  bool sorted = true;
  for (std::size_t i = 1; i < n && sorted; i++)
    sorted = long(c[i - 1]) <= long(c[i]);
  check(sorted && long(c[0]) == long(1000000 - (n - 1)), "sort");

  int all = 0;
  MPI_Allreduce(&fails, &all, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0)
    std::printf("%s (%d fallas, %zu procesos)\n", all ? "FALLO" : "OK", all, p);
  mp::finalize();
  MPI_Finalize();
  return all != 0;
}
