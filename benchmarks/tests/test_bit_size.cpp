// CPU-only unit test for the kernel-type bit-width table (no GPU required)
#include "benchmarks/mma_kernel_names.h"

#include <iostream>
#include <string>
#include <vector>

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::cerr << "FAIL: " #expr " at line " << __LINE__ << std::endl;        \
      failures++;                                                              \
    }                                                                          \
  } while (0)

int main() {
  int failures = 0;

  // Every kernel type token emitted by getSupportedKernels on the NVIDIA
  // branch (mma, bmma and tcgen05 names), pinned against the exact table.
  CHECK(getBitSize("mma_f16_16_16_16") == 16);
  CHECK(getBitSize("mma_s4_8_8_32") == 4);
  CHECK(getBitSize("mma_s8_16_16_16") == 8);
  CHECK(getBitSize("mma_s8_16_8_32") == 8);
  CHECK(getBitSize("bmma_b1_8_8_128_xor") == 1);
  CHECK(getBitSize("bmma_b1_8_8_128_and") == 1);
  CHECK(getBitSize("bmma_b1_16_8_256_xor") == 1);
  CHECK(getBitSize("bmma_b1_16_8_256_and") == 1);
  CHECK(getBitSize("mma_bf16_16_16_16") == 16);
  CHECK(getBitSize("mma_tf32_16_16_8") == 32);
  CHECK(getBitSize("mma_e4m3_16_8_32") == 8);
  CHECK(getBitSize("mma_e5m2_16_8_32") == 8);
  CHECK(getBitSize("mma_e2m1_16_8_64") == 4);
  CHECK(getBitSize("mma_e3m2_16_8_32") == 6);
  CHECK(getBitSize("tcgen05_f16_128_128_64") == 16);
  CHECK(getBitSize("tcgen05_bf16_128_128_64") == 16);
  CHECK(getBitSize("tcgen05_tf32_128_128_32") == 32);
  CHECK(getBitSize("tcgen05_s8_128_128_128") == 8);
  CHECK(getBitSize("tcgen05_e4m3_128_128_128") == 8);
  CHECK(getBitSize("tcgen05_e5m2_128_128_128") == 8);

  // Every kernel type token emitted by getSupportedKernels on the HIP branch.
  CHECK(getBitSize("mma_f32_16_16_16") == 32);
  CHECK(getBitSize("mma_f64_16_16_16") == 64);
  CHECK(getBitSize("mma_fp8_16_16_32") == 8);
  CHECK(getBitSize("mma_bf8_16_16_32") == 8);
  CHECK(getBitSize("mma_xf32_16_16_8") == 32);

  // Unknown type returns 0.
  CHECK(getBitSize("mma_unknown_16_16_16") == 0);

  // The fp6 row (e3m2, width 6) sorts between the 8-bit and 4-bit kernels.
  // The exact table preserves this order for every token.
  {
    std::vector<std::string> kernels = {"mma_e2m1_16_8_64", "mma_f16_16_16_16",
                                        "mma_e3m2_16_8_32", "mma_e4m3_16_8_32"};
    auto sorted = sortKernelsByBitSize(kernels);
    CHECK(sorted[0] == "mma_f16_16_16_16"); // 16
    CHECK(sorted[1] == "mma_e4m3_16_8_32"); // 8
    CHECK(sorted[2] == "mma_e3m2_16_8_32"); // 6
    CHECK(sorted[3] == "mma_e2m1_16_8_64"); // 4
  }

  if (failures == 0) {
    std::cout << "All tests passed" << std::endl;
    return 0;
  } else {
    std::cerr << failures << " test(s) failed" << std::endl;
    return 1;
  }
}
