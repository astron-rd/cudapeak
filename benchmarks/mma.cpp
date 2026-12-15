#include <iostream>

#include "common/Benchmark.h"
#include "common/KernelFactory.h"
#include "mma_kernel_names.h"

#include "kernels/mma.cu.o.h"

std::vector<std::string> getSupportedKernels(Benchmark &benchmark) {
  std::vector<std::string> kernel_names;

  // Always supported across all platforms
  kernel_names.push_back("mma_f16_16_16_16");

#if defined(__HIP_PLATFORM_AMD__)
  // AMD-specific kernels
  kernel_names.push_back("mma_s8_16_16_32");

  if (benchmark.isCDNA()) {
    kernel_names.push_back("mma_f32_16_16_16");
  }
  if (benchmark.isCDNA2() || benchmark.isCDNA3()) {
    kernel_names.push_back("mma_f64_16_16_16");
  }
  if (benchmark.isCDNA3()) {
    kernel_names.push_back("mma_fp8_16_16_32");
    kernel_names.push_back("mma_bf8_16_16_32");
    kernel_names.push_back("mma_xf32_16_16_8");
  }
#else
  // NVIDIA-specific kernels
  if (!benchmark.isVolta()) {
    kernel_names.push_back("mma_s4_8_8_32");
    kernel_names.push_back("mma_s8_16_16_16");
    kernel_names.push_back("mma_s8_16_8_32");

    kernel_names.push_back("bmma_b1_8_8_128_xor");
    if (!benchmark.isTuring()) {
      kernel_names.push_back("bmma_b1_8_8_128_and");
      kernel_names.push_back("bmma_b1_16_8_256_xor");
      kernel_names.push_back("bmma_b1_16_8_256_and");
      kernel_names.push_back("mma_bf16_16_16_16");
      kernel_names.push_back("mma_tf32_16_16_8");
    }
  }

  if (benchmark.isAda() || benchmark.isHopper() || benchmark.isBlackwell()) {
    kernel_names.push_back("mma_e4m3_16_8_32");
    kernel_names.push_back("mma_e5m2_16_8_32");
  }

  if (benchmark.isBlackwell() && !benchmark.isThor()) {
    kernel_names.push_back("mma_e2m1_16_8_64");
    kernel_names.push_back("mma_e3m2_16_8_32");
  }

  // On Thor (sm_110), tcgen05 (UMMA) has a much higher peak throughput than
  // the warp-level mma.sync kernels above.
  if (benchmark.isThor()) {
    kernel_names.push_back("tcgen05_f16_128_128_64");
    kernel_names.push_back("tcgen05_bf16_128_128_64");
    kernel_names.push_back("tcgen05_tf32_128_128_32");
    kernel_names.push_back("tcgen05_s8_128_128_128");
    kernel_names.push_back("tcgen05_e4m3_128_128_128");
    kernel_names.push_back("tcgen05_e5m2_128_128_128");
  }
#endif

  return sortKernelsByBitSize(kernel_names);
}

int main(int argc, const char *argv[]) {
  Benchmark benchmark(argc, argv);

  if (benchmark.verifyRequested()) {
    std::cerr << "verify: not implemented for this benchmark" << std::endl;
    return EXIT_FAILURE;
  }

#if defined(__HIP_PLATFORM_AMD__)
  if (benchmark.isRDNA2()) {
    std::cout << "RDNA2 is not supported." << std::endl;
    return EXIT_SUCCESS;
  }
#endif

  KernelFactory kernel_factory(mma_source);
  const std::vector<std::string> kernel_names = getSupportedKernels(benchmark);
  auto kernels =
      kernel_factory.compileKernels(benchmark.getDevice(), kernel_names);

  // Parameters
  int multiProcessorCount = benchmark.multiProcessorCount();
  int maxThreadsPerBlock = benchmark.maxThreadsPerBlock();

  // Kernel dimensions
  int nr_thread_blocks = multiProcessorCount * 512;
  int nr_warps_per_thread_block = 4;
  dim3 grid(nr_thread_blocks);
  unsigned warp_size = 32;
#if defined(__HIP_PLATFORM_AMD__)
  if (benchmark.isCDNA()) {
    warp_size = 64;
  }
#endif
  dim3 block(warp_size, nr_warps_per_thread_block);

  size_t sizeof_data = nr_warps_per_thread_block * 16 * 16 * sizeof(int);

  // Amount of work performed
  int nr_iterations = 32768;
  const double gops_mma =
      1e-9 * nr_iterations * nr_warps_per_thread_block * nr_thread_blocks;
  const double gbytes = 0;

  benchmark.allocate(sizeof_data);

  // tcgen05 kernels run one CTA per SM and issue umma_repeat tile iterations
  // into a single TMEM accumulator. umma_repeat must match
  // kernels/mma_tcgen05.cuh.
  const int umma_repeat = 20000;
  const int umma_ctas = multiProcessorCount;
  const double gops_umma = 1e-9 * static_cast<double>(umma_ctas) * umma_repeat;

  // Run benchmark
  for (int i = 0; i < benchmark.nrBenchmarks(); i++) {
    for (int j = 0; j < kernel_names.size(); j++) {
      const std::string &kernel_name = kernel_names[j];
      auto [m, n, k] = extractFragmentSizes(kernel_name);
      double gops = gops_mma;
      dim3 launch_grid = grid;
      if (kernel_name.rfind("tcgen05_", 0) == 0) {
        gops = gops_umma;
        launch_grid = dim3(umma_ctas);
      }
      benchmark.run(kernels[j], launch_grid, block, kernel_name,
                    gops * (m * n * k * 2), gbytes);
    }
  }

  return EXIT_SUCCESS;
}
