#ifndef MMA_KERNEL_NAMES_H
#define MMA_KERNEL_NAMES_H

#include <algorithm>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "common/string_utils.h"

// Pure helper functions for kernel name parsing, testable without a GPU.

inline int getBitSize(const std::string &kernel_name) {
  const std::string type = split(kernel_name, '_')[1];

  // Exact match table over the kernel type tokens emitted by
  // getSupportedKernels on both vendor branches. The table preserves the
  // widths the previous special-case chain plus digit extraction produced
  // for every real token (e3m2 -> 6 was already special-cased), and unlike
  // digit extraction it rejects unknown tokens instead of guessing: e.g.
  // mma_e8m0 previously parsed as 8 by accident. Unknown types return 0.
  static const std::unordered_map<std::string, int> bit_sizes = {
      {"f16", 16}, {"bf16", 16}, {"f32", 32},  {"f64", 64},  {"s8", 8},
      {"s4", 4},   {"b1", 1},    {"tf32", 32}, {"xf32", 32}, {"e4m3", 8},
      {"e5m2", 8}, {"e2m1", 4},  {"e3m2", 6},  {"fp8", 8},   {"bf8", 8},
  };

  auto it = bit_sizes.find(type);
  return it != bit_sizes.end() ? it->second : 0;
}

inline std::vector<std::string>
sortKernelsByBitSize(std::vector<std::string> &kernels) {
  // Create a vector of pairs (bit_size, original_index) for stable sorting
  std::vector<std::pair<int, size_t>> bit_sizes;
  for (size_t i = 0; i < kernels.size(); ++i) {
    bit_sizes.emplace_back(getBitSize(kernels[i]), i);
  }

  // Stable sort based on bit size
  std::stable_sort(
      bit_sizes.begin(), bit_sizes.end(),
      [](const auto &a, const auto &b) { return a.first > b.first; });

  // Reorder the kernels based on the sorted indices
  std::vector<std::string> sorted_kernels;
  for (const auto &[bit_size, idx] : bit_sizes) {
    sorted_kernels.push_back(kernels[idx]);
  }

  return sorted_kernels;
}

inline std::tuple<int, int, int>
extractFragmentSizes(const std::string &input) {
  // Split the string by underscores
  auto parts = split(input, '_');

  // We need at least 5 parts (with optional parts after)
  if (parts.size() < 5) {
    throw std::invalid_argument("Input string doesn't contain enough parts");
  }

  try {
    int m = std::stoi(parts[2]);
    int n = std::stoi(parts[3]);
    int k = std::stoi(parts[4]);
    return std::make_tuple(m, n, k);
  } catch (const std::invalid_argument &) {
    throw std::invalid_argument("Failed to convert fragment sizes to integers");
  } catch (const std::out_of_range &) {
    throw std::invalid_argument("Fragment size value is out of range");
  }
}

#endif // MMA_KERNEL_NAMES_H
