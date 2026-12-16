#include "FillDeterministic.h"

#include <cstring>
#include <iostream>

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "FAIL " << #cond << " at line " << __LINE__ << std::endl;   \
      failures++;                                                              \
    }                                                                          \
  } while (0)

int main() {
  int failures = 0;

  // Determinism: same seed produces identical bytes.
  unsigned char a[4096], b[4096];
  fillDeterministic(a, sizeof(a));
  fillDeterministic(b, sizeof(b));
  CHECK(std::memcmp(a, b, sizeof(a)) == 0);

  // Different seeds produce different bytes.
  unsigned char c[4096];
  fillDeterministic(c, sizeof(c), 12345);
  CHECK(std::memcmp(a, c, sizeof(a)) != 0);

  // The fill is not constant (the old 0x01010101 pattern is).
  bool all_same = true;
  for (size_t i = 1; i < sizeof(a); i++)
    if (a[i] != a[0]) {
      all_same = false;
      break;
    }
  CHECK(!all_same);

  // Golden bytes: pin the first 8 bytes of the default-seed sequence so a
  // change to the LCG constants, seed, or store granularity fails even
  // when the output properties above still hold.
  static const unsigned char golden[8] = {0x00, 0xBC, 0x46, 0xBF,
                                          0x21, 0xEE, 0xEA, 0x2C};
  CHECK(std::memcmp(a, golden, sizeof(golden)) == 0);

  // Non-multiple-of-8 lengths: the tail is filled from one more state
  // step and must not read or write past the buffer.
  {
    unsigned char small[13] = {0};
    fillDeterministic(small, sizeof(small));
    bool any_set = false;
    for (size_t i = 0; i < sizeof(small); i++)
      if (small[i] != 0) {
        any_set = true;
        break;
      }
    CHECK(any_set);
    CHECK(std::memcmp(small, a, 8) == 0); // first word matches the full fill
  }

  if (failures == 0) {
    std::cout << "test-fill-deterministic PASS" << std::endl;
    return 0;
  }
  std::cout << failures << " check(s) failed" << std::endl;
  return 1;
}
