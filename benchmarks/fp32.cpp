#include <cmath>
#include <iostream>
#include <vector>

#include "common/common.h"

#include "kernels/fp32.cu.o.h"

namespace {
// Verify on a small capped workload (issue #40): a couple of warps is enough
// to catch the compiler optimizing instructions away. The per-thread result
// does not depend on the grid size, and the nr_outer x nr_inner chain length
// is unchanged, so the anti-folding property stays under test.
constexpr int VERIFY_THREADS = 512;
constexpr int VERIFY_BLOCK = 256;
constexpr int NR_OUTER = 4096;
constexpr int NR_INNER = 1024;

// Host reference for fp32_kernel: the same unrolled fma chain per inner
// step, in the kernel's exact order. std::fmaf gives single-rounding
// semantics matching the fma.rn.f32 / __builtin_fmaf the kernel uses; plain
// a + b * c would round twice and drift.
float fp32_reference(int thread_index) {
  float a_x = static_cast<float>(thread_index);
  float a_y = static_cast<float>(thread_index + 1);
  const float b_x = 1.0f, b_y = 2.0f, c_x = 3.0f, c_y = 4.0f;

  for (int outer = 0; outer < NR_OUTER; outer++) {
    for (int i = 0; i < NR_INNER; i++) {
      a_x = std::fmaf(b_x, c_x, a_x);
      a_x = std::fmaf(-b_y, c_y, a_x);
      a_y = std::fmaf(b_x, c_y, a_y);
      a_y = std::fmaf(b_y, c_x, a_y);
    }
  }
  return a_x + a_y;
}
} // namespace

int main(int argc, const char *argv[]) {
  Benchmark benchmark(argc, argv);
  KernelFactory kernel_factory(fp32_source);
  auto kernel =
      kernel_factory.compileKernel(benchmark.getDevice(), "fp32_kernel");

  // Parameters
  int multiProcessorCount = benchmark.multiProcessorCount();
  int maxThreadsPerBlock = benchmark.maxThreadsPerBlock();

  // Amount of work performed
  const int nr_outer = 4096;
  const int nr_inner = 1024;
  const double gops = (1e-9 * multiProcessorCount * maxThreadsPerBlock) *
                      (1ULL * nr_outer * nr_inner * 8);
  const double gbytes = 0;

  // Kernel dimensions
  dim3 grid(multiProcessorCount);
  dim3 block(maxThreadsPerBlock);

  // Allocate memory
  benchmark.allocate(multiProcessorCount * maxThreadsPerBlock * sizeof(float));

  if (benchmark.verifyRequested()) {
    cu::DeviceMemory d_out(VERIFY_THREADS * sizeof(float));
    cu::Stream &stream = benchmark.getStream();

    const int n = VERIFY_THREADS;
    std::vector<const void *> args{d_out.parameter(), &n};
    dim3 vgrid(VERIFY_THREADS / VERIFY_BLOCK), vblock(VERIFY_BLOCK);
    stream.launchKernel(*kernel, vgrid.x, 1, 1, vblock.x, 1, 1, 0, args);
    stream.synchronize();

    std::vector<float> got(VERIFY_THREADS);
    stream.memcpyDtoHAsync(got.data(), d_out, VERIFY_THREADS * sizeof(float));
    stream.synchronize();

    // The fma chain amplifies any last-bit difference between the host and
    // the device fma, so compare with a small relative tolerance instead of
    // bitwise equality (design note 40a: settled empirically, not assumed).
    bool ok = true;
    for (int t = 0; t < VERIFY_THREADS; t++) {
      const float expected = fp32_reference(t);
      const float diff = std::fabs(got[t] - expected);
      const float tol = 1e-4f * std::fabs(expected);
      if (diff > tol) {
        std::cerr << "verify FAIL fp32 at thread " << t << ": expected "
                  << expected << ", got " << got[t] << " (diff " << diff
                  << ", tol " << tol << ")" << std::endl;
        ok = false;
        break;
      }
    }
    if (ok)
      std::cout << "verify: PASS fp32" << std::endl;
    else
      exit(EXIT_FAILURE);
    return EXIT_SUCCESS;
  }

  // Run benchmark
  for (int i = 0; i < benchmark.nrBenchmarks(); i++) {
    benchmark.run(kernel, grid, block, "fp32", gops, gbytes);
  }

  return EXIT_SUCCESS;
}
