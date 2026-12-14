#include <climits>

#include "common.h"

size_t roundToPowOf2(size_t number) {
  if (number == 0)
    return 0;
  // Largest power of two <= number.
  size_t result = 1;
  while ((result << 1) <= number && result <= (SIZE_MAX >> 1))
    result <<= 1;
  return result;
}
