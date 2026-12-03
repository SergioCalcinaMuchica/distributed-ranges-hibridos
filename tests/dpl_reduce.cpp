// oneDPL reduce/scan en el backend CUDA
#include <oneapi/dpl/execution>
#include <oneapi/dpl/async>
#include <oneapi/dpl/numeric>
#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <oneapi/dpl/algorithm>
int main() {
#ifdef CTX
  auto devs = sycl::platform().get_devices();
  auto *ctx = new sycl::context(devs);
  sycl::queue q(*ctx, devs[0]);
#else
  sycl::queue q;
#endif
  std::cout << q.get_device().get_info<sycl::info::device::name>() << "\n";
  const size_t n = NELEM;
  float *p = sycl::malloc_device<float>(n, q);
  q.fill(p, 1.0f, n).wait();
  // 1) sycl::reduction pura
  float *r = sycl::malloc_shared<float>(1, q); *r = 0;
  q.parallel_for(sycl::range<1>(n), sycl::reduction(r, sycl::plus<float>()),
                 [=](sycl::id<1> i, auto &s) { s += p[i]; }).wait();
  std::cout << "sycl::reduction = " << *r << "\n";
  // 2) oneDPL reduce
  auto pol = oneapi::dpl::execution::make_device_policy(q);
  float s = std::reduce(pol, p, p + n, 0.0f);
  std::cout << "oneDPL reduce = " << s << "\n";
  // 3) oneDPL copy desde host (usa sycl::buffer + accessors)
  std::vector<float> h(n, 2.0f);
  std::copy(pol, h.begin(), h.end(), p);
  std::cout << "oneDPL copy host->dev ok, reduce = " << std::reduce(pol, p, p + n, 0.0f) << "\n";
  // 4) inclusive_scan
  std::inclusive_scan(pol, p, p + n, p);
  float last; q.memcpy(&last, p + n - 1, sizeof(float)).wait();
  std::cout << "oneDPL inclusive_scan last = " << last << "\n";
}
