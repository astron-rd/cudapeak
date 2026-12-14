#ifndef COMMON_H
#define COMMON_H

#include <string>
#include <vector>

#include "Benchmark.h"
#include "KernelFactory.h"
#include "Measurement.h"
#include "string_utils.h"

static constexpr int w1 = 20;
static constexpr int w2 = 7;

size_t roundToPowOf2(size_t number);

#endif // end COMMON_H
