// Revisa aligned() con segmentos ponderados
#include <cstdio>
#include <dr/mp.hpp>
namespace mp = dr::mp;
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  mp::init();
  mp::distributed_vector<int> v0(10), v1(10);
  auto sub = rng::subrange(v0.begin() + 1, v0.end() - 1);
  auto drp = rng::views::drop(v1, 2);
  if (mp::rank() == 0) {
    for (auto &&s : dr::ranges::segments(sub))
      std::printf("subrange seg: rank %zu size %ld\n", (size_t)dr::ranges::rank(s), (long)rng::distance(s));
    for (auto &&s : dr::ranges::segments(drp))
      std::printf("drop seg:     rank %zu size %ld\n", (size_t)dr::ranges::rank(s), (long)rng::distance(s));
    std::printf("aligned = %d\n", (int)mp::aligned(sub, drp));
  }
  mp::finalize();
  MPI_Finalize();
}
