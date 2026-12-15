#include "common/common.h"
#include <iostream>

#include "fp32_sincos.h"
#include "kernels/fp32_sincos_sfu.cu.o.h"

int main(int argc, const char *argv[]) {
  Benchmark benchmark(argc, argv);

  if (benchmark.verifyRequested()) {
    std::cerr << "verify: not implemented for this benchmark" << std::endl;
    return EXIT_FAILURE;
  }

  KernelFactory kernel_factory(fp32_sincos_sfu_source);

  const std::vector<std::string> kernel_names{
      "fp32_sincos_sfu_1_8",  "fp32_sincos_sfu_1_4",  "fp32_sincos_sfu_1_2",
      "fp32_sincos_sfu_1_1",  "fp32_sincos_sfu_2_1",  "fp32_sincos_sfu_4_1",
      "fp32_sincos_sfu_8_1",  "fp32_sincos_sfu_16_1", "fp32_sincos_sfu_32_1",
      "fp32_sincos_sfu_64_1", "fp32_sincos_sfu_128_1"};

  auto kernels =
      kernel_factory.compileKernels(benchmark.getDevice(), kernel_names);
  const std::vector<std::string> names = transform(kernel_names);

  // Parameters
  int multiProcessorCount = benchmark.multiProcessorCount();
  int maxThreadsPerBlock = benchmark.maxThreadsPerBlock();

  // Amount of work performed
  const int nr_outer = 4096;
  const int nr_inner = 1024;
  const double gops = (1e-9 * multiProcessorCount * maxThreadsPerBlock) *
                      (1ULL * nr_outer * nr_inner * 2);
  const double gbytes = 0;

  // Kernel dimensions
  dim3 grid(multiProcessorCount);
  dim3 block(maxThreadsPerBlock);

  // Allocate memory
  benchmark.allocate(multiProcessorCount * maxThreadsPerBlock * sizeof(float));

  // Run benchmark
  for (int i = 0; i < benchmark.nrBenchmarks(); i++) {
    for (int j = 0; j < kernels.size(); j++) {
      benchmark.run(kernels[j], grid, block, names[j], gops, gbytes);
    }
  }

  return EXIT_SUCCESS;
}
