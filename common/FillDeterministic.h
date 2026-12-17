#ifndef FILL_DETERMINISTIC_H
#define FILL_DETERMINISTIC_H

#include <cstddef>
#include <cstdint>
#include <cstring>

// Deterministic pseudo-random fill shared by the benchmark input buffers.
// test_fill_deterministic.cpp pins the first 8 bytes of the default-seed
// sequence; changing the constants, the seed, or the store granularity
// must update that golden.
// A constant fill (the old 0x01010101 pattern) is a mild cousin of the
// zero-data bias: fixed patterns let stride and aliasing bugs hide behind
// uniform data. The sequence is a fixed LCG, so identical on every run and
// every card, keeping results comparable across builds.
// The state advances once per 8 bytes and the word is stored unaligned:
// a byte-wise LCG costs ~30-40 s of startup on the 96 GiB+ stream buffers
// this suite targets, eight words at a time removes that.
inline void fillDeterministic(void *data, size_t bytes,
                              uint64_t seed = 0x9E3779B97F4A7C15ull) {
  auto *p = static_cast<unsigned char *>(data);
  uint64_t state = seed;
  size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    std::memcpy(p + i, &state, sizeof(state));
  }
  if (i < bytes) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    std::memcpy(p + i, &state, bytes - i);
  }
}

#endif // FILL_DETERMINISTIC_H
