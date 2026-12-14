#ifndef COMMON_H
#define COMMON_H

#include <sstream>
#include <string>
#include <vector>

#include "Benchmark.h"
#include "KernelFactory.h"
#include "Measurement.h"

static constexpr int w1 = 20;
static constexpr int w2 = 7;

unsigned roundToPowOf2(unsigned number);

inline std::vector<std::string> split(const std::string &s, char delimiter) {
  std::vector<std::string> tokens;
  std::string token;
  std::istringstream tokenStream(s);
  while (std::getline(tokenStream, token, delimiter)) {
    tokens.push_back(token);
  }
  return tokens;
}

#endif // end COMMON_H
