#include <iostream>
#include <string>
#include <vector>

#include "benchmarks/mma_kernel_names.h"

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::cerr << "FAIL: " #expr " at line " << __LINE__ << std::endl;        \
      failures++;                                                              \
    }                                                                          \
  } while (0)

int main() {
  int failures = 0;

  // getBitSize: special cases
  CHECK(getBitSize("mma_e4m3_16_8_32") == 8);
  CHECK(getBitSize("mma_e5m2_16_8_32") == 8);
  CHECK(getBitSize("mma_e2m1_16_8_64") == 4);
  CHECK(getBitSize("mma_e3m2_16_8_32") == 6);
  CHECK(getBitSize("mma_tf32_16_16_8") == 32);
  CHECK(getBitSize("mma_xf32_16_16_8") == 32);

  // getBitSize: fp8 and bf8 (AMD CDNA3) resolve through the digit extraction
  CHECK(getBitSize("mma_fp8_16_16_32") == 8);
  CHECK(getBitSize("mma_bf8_16_16_32") == 8);

  // getBitSize: digit extraction
  CHECK(getBitSize("mma_f16_16_16_16") == 16);
  CHECK(getBitSize("mma_s8_16_16_16") == 8);
  CHECK(getBitSize("mma_s8_16_8_32") == 8);
  CHECK(getBitSize("mma_f64_16_16_16") == 64);
  CHECK(getBitSize("bmma_b1_8_8_128_xor") == 1);
  CHECK(getBitSize("bmma_b1_16_8_256_and") == 1);

  // getBitSize: unknown type returns 0
  CHECK(getBitSize("mma_unknown_16_16_16") == 0);

  // sortKernelsByBitSize: stable sort descending by bit size
  {
    std::vector<std::string> kernels = {"mma_f16_16_16_16", "mma_e3m2_16_8_32",
                                        "mma_e4m3_16_8_32", "mma_e2m1_16_8_64",
                                        "mma_tf32_16_16_8"};
    auto sorted = sortKernelsByBitSize(kernels);
    // Descending by bit size: tf32(32), f16(16), e4m3(8), e3m2(6), e2m1(4)
    CHECK(sorted[0] == "mma_tf32_16_16_8");
    CHECK(sorted[1] == "mma_f16_16_16_16");
    CHECK(sorted[2] == "mma_e4m3_16_8_32");
    CHECK(sorted[3] == "mma_e3m2_16_8_32");
    CHECK(sorted[4] == "mma_e2m1_16_8_64");
  }

  // extractFragmentSizes
  {
    auto [m, n, k] = extractFragmentSizes("mma_f16_16_16_16");
    CHECK(m == 16);
    CHECK(n == 16);
    CHECK(k == 16);
  }
  {
    auto [m, n, k] = extractFragmentSizes("bmma_b1_16_8_256_and");
    CHECK(m == 16);
    CHECK(n == 8);
    CHECK(k == 256);
  }

  if (failures == 0) {
    std::cout << "All tests passed" << std::endl;
    return 0;
  } else {
    std::cerr << failures << " test(s) failed" << std::endl;
    return 1;
  }
}
