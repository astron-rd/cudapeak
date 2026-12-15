#include <cstdint>
#include <iostream>
#include <vector>

#include "common/common.h"

#include "kernels/int32.cu.o.h"

namespace {
// Verify on a small capped workload (issue #40): a couple of warps is enough
// to catch the compiler optimizing instructions away. The per-thread result
// does not depend on the grid size, and the nr_outer x nr_inner chain length
// is unchanged, so the anti-folding property stays under test.
constexpr int VERIFY_THREADS = 512;
constexpr int VERIFY_BLOCK = 256;
constexpr int NR_OUTER = 4096;
constexpr int NR_INNER = 1024;

// Host reference for int32_kernel: the same unrolled wrapping multiply-add
// chain per inner step. The kernel uses mad.lo.s32 (low 32 bits of the
// product plus the addend), and the HIP branch computes in unsigned, so the
// reference wraps in unsigned and reinterprets.
std::vector<int> int32_reference(int thread_index, int block_size) {
  // b = (1 + zero, 2 + zero), c = (3 + zero, 4 + zero), zero = blockDim >> 16
  const int zero = block_size >> 16;
  const unsigned b_x = static_cast<unsigned>(1 + zero);
  const unsigned b_y = static_cast<unsigned>(2 + zero);
  const unsigned c_x = static_cast<unsigned>(3 + zero);
  const unsigned c_y = static_cast<unsigned>(4 + zero);

  unsigned a_x = static_cast<unsigned>(thread_index);
  unsigned a_y = static_cast<unsigned>(thread_index + 1);

  for (int outer = 0; outer < NR_OUTER; outer++) {
    for (int i = 0; i < NR_INNER; i++) {
      a_x = a_x * b_x + c_x;
      a_x = a_x * b_y + c_y;
      a_y = a_y * b_x + c_y;
      a_y = a_y * b_y + c_x;
    }
  }
  return {static_cast<int>(a_x + a_y)};
}
} // namespace

int main(int argc, const char *argv[]) {
  Benchmark benchmark(argc, argv);
  KernelFactory kernel_factory(int32_source);
  auto kernel =
      kernel_factory.compileKernel(benchmark.getDevice(), "int32_kernel");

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
  benchmark.allocate(multiProcessorCount * maxThreadsPerBlock * sizeof(int));

  if (benchmark.verifyRequested()) {
    cu::DeviceMemory d_out(VERIFY_THREADS * sizeof(int));
    cu::Stream &stream = benchmark.getStream();

    const int n = VERIFY_THREADS;
    std::vector<const void *> args{d_out.parameter(), &n};
    dim3 vgrid(VERIFY_THREADS / VERIFY_BLOCK), vblock(VERIFY_BLOCK);
    stream.launchKernel(*kernel, vgrid.x, 1, 1, vblock.x, 1, 1, 0, args);
    stream.synchronize();

    std::vector<int> got(VERIFY_THREADS);
    stream.memcpyDtoHAsync(got.data(), d_out, VERIFY_THREADS * sizeof(int));
    stream.synchronize();

    bool ok = true;
    for (int t = 0; t < VERIFY_THREADS; t++) {
      const std::vector<int> expected = int32_reference(t, VERIFY_BLOCK);
      if (got[t] != expected[0]) {
        std::cerr << "verify FAIL int32 at thread " << t << ": expected "
                  << expected[0] << ", got " << got[t] << std::endl;
        ok = false;
        break;
      }
    }
    if (ok)
      std::cout << "verify: PASS int32" << std::endl;
    else
      exit(EXIT_FAILURE);
    return EXIT_SUCCESS;
  }

  // Run benchmark
  for (int i = 0; i < benchmark.nrBenchmarks(); i++) {
    benchmark.run(kernel, grid, block, "int32", gops, gbytes);
  }

  return EXIT_SUCCESS;
}
