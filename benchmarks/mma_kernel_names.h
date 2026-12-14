#ifndef MMA_KERNEL_NAMES_H
#define MMA_KERNEL_NAMES_H

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

// Local split(): kept out of common/common.h so this header stays free of
// cudawrappers and the unit test can compile without a GPU toolkit.
inline std::vector<std::string> split(const std::string &s, char delimiter) {
  std::vector<std::string> tokens;
  std::string token;
  std::istringstream tokenStream(s);
  while (std::getline(tokenStream, token, delimiter)) {
    tokens.push_back(token);
  }
  return tokens;
}

// Pure helper functions for kernel name parsing, testable without a GPU.

inline int getBitSize(const std::string &kernel_name) {
  const std::string type = split(kernel_name, '_')[1];

  // Handle special cases first
  if (type == "e4m3" || type == "e5m2") {
    return 8;
  } else if (type == "e2m1") {
    return 4;
  } else if (type == "e3m2") {
    return 6;
  } else if (type == "tf32" || type == "xf32") {
    return 32;
  }

  // Default case: try to extract number from type (e.g., "16" from "f16")
  for (char c : type) {
    if (isdigit(c)) {
      return atoi(type.substr(type.find_first_of("0123456789")).c_str());
    }
  }

  // Unknown type
  return 0;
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
