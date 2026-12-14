#ifndef STREAM_SIZE_H
#define STREAM_SIZE_H

#include <cstddef>
#include <cstdint>

// Number of elements of type T in the stream benchmark buffers, derived
// from the total device memory. Four arrays of T are allocated, so the
// element count is total_mem / sizeof(T) / 4, rounded down to a power of
// two so the grid divides evenly.
//
// Kept free of GPU dependencies so the unit test can compile without a
// toolkit. roundToPowOf2 in common/common.cpp implements the same rule
// for the live path; this header is the testable copy of the decision.
inline size_t streamBufferSize(size_t total_mem_bytes, size_t sizeof_T) {
  const size_t N = total_mem_bytes / sizeof_T / 4;
  if (N == 0)
    return 0;
  size_t result = 1;
  while ((result << 1) <= N && result <= (SIZE_MAX >> 1))
    result <<= 1;
  return result;
}

#endif // STREAM_SIZE_H
