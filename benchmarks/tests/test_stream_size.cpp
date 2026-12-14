#include <climits>
#include <cstddef>
#include <iostream>

#include "benchmarks/stream_size.h"

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::cerr << "FAIL: " #expr " at line " << __LINE__ << std::endl;        \
      failures++;                                                              \
    }                                                                          \
  } while (0)

// Regression test for issue #38: the stream buffer size must stay 64-bit.
// The old path truncated the element count to 32 bits (roundToPowOf2 took
// unsigned) and passed it to the kernels as int len, so on large-memory
// cards the count wrapped or went negative and the kernels moved no bytes
// while the driver still reported bandwidth from the untruncated size.

int main() {
  int failures = 0;
  const size_t GB = 1024ull * 1024ull * 1024ull;

  // A4000 16GB class: 15352 MiB, sizeof(T)=4 -> N ~ 1.0e9, rounds to 2^29.
  // Happy path must be unchanged from the old behaviour.
  CHECK(streamBufferSize(15352ull * 1024ull * 1024ull, 4) == (1ull << 29));

  // A100 40GB: 40 GiB, sizeof(T)=4 -> N = 2.5e9 (fits in 32 bits unsigned
  // but not in int). Old path: roundToPowOf2 -> 2^31, int len negative.
  // New path: N stays 2.5e9, rounds to 2^31 which is fine as size_t.
  CHECK(streamBufferSize(40ull * GB, 4) == (1ull << 31));

  // 128 GB Spark GB10: N = 8.0e9 wraps in 32 bits unsigned to ~3.7e9,
  // then rounds to 2^31 -> negative int len. New path keeps 8.0e9,
  // which rounds down to 2^33 (8.0e9 < 2^33 = 8.59e9).
  CHECK(streamBufferSize(128ull * GB, 4) == (1ull << 33));

  // 96 GB card: N = 6.0e9, old path truncated to ~1.7e9 and silently
  // measured a small buffer. New path rounds to 2^32 (6.0e9 < 2^33).
  CHECK(streamBufferSize(96ull * GB, 4) == (1ull << 32));

  // Double precision halves the element count.
  CHECK(streamBufferSize(40ull * GB, 8) == (1ull << 30));

  // The result must always be a power of two and never exceed the input.
  for (size_t gb = 1; gb <= 128; gb += 7) {
    size_t total = gb * GB;
    for (size_t sz : {4u, 8u}) {
      size_t n = streamBufferSize(total, sz);
      CHECK(n > 0);
      CHECK((n & (n - 1)) == 0); // power of two
      CHECK(n * sz <= total);    // fits in the memory budget
      CHECK(n <= LLONG_MAX);     // positive as a signed 64-bit length
    }
  }

  if (failures == 0) {
    std::cout << "All tests passed" << std::endl;
    return 0;
  }
  std::cout << failures << " test(s) failed" << std::endl;
  return 1;
}
