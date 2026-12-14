#include <iomanip>
#include <string>
#include <vector>

#include "common/string_utils.h"

std::vector<std::string>
transform(const std::vector<std::string> &kernel_names) {
  std::vector<std::string> result;

  for (const auto &name : kernel_names) {
    auto parts = split(name, '_');
    if (parts.size() < 5) {
      continue;
    }

    std::ostringstream oss;
    oss << "fma:" << parts[1] << " (" << parts[2] << ") -> " << std::setw(4)
        << parts[3] << ":" << parts[4];

    result.push_back(oss.str());
  }

  return result;
}
