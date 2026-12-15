#ifndef ARCHITECTURE_H
#define ARCHITECTURE_H

#include <string>

// Single source of truth for architecture gating. The device reports an arch
// string such as "sm_89", "sm_120a", "gfx90a" or "gfx1101"; it is parsed once
// here into a vendor, a family and an exact revision. Every predicate below
// derives from that table, so adding an architecture means adding one row
// here instead of string comparisons scattered through Benchmark.cpp and the
// kernels.
//
// Matching is on whole tokens, not substrings: "sm_90" does not match a
// hypothetical "sm_900", and "gfx90a" is revision 90 with the
// architecture-specific suffix.

enum class ArchVendor { NVIDIA, AMD, Unknown };

enum class ArchFamily {
  Unknown,
  // NVIDIA
  Volta,     // sm_70
  Turing,    // sm_75
  Ampere,    // sm_80 .. sm_87
  Ada,       // sm_89
  Hopper,    // sm_90, sm_90a
  Blackwell, // sm_100 and up, split into the classes below
  // AMD
  CDNA1, // gfx908, gfx90c
  CDNA2, // gfx90a
  CDNA3, // gfx940, gfx941, gfx942
  RDNA1, // gfx1010 .. gfx1013
  RDNA2, // gfx1030 .. gfx1036
  RDNA3, // gfx1100 .. gfx1103
};

struct ArchInfo {
  ArchVendor vendor = ArchVendor::Unknown;
  ArchFamily family = ArchFamily::Unknown;
  int revision = 0;           // numeric part: sm_89 -> 89, gfx90a -> 90
  bool arch_specific = false; // trailing "a": arch-specific instructions
};

// Parse an arch string. A string that is not of the form sm_<NN>[a] or
// gfx<NNN>[suffix] yields an ArchInfo with vendor Unknown.
inline ArchInfo parseArch(const std::string &arch) {
  ArchInfo info;

  // Read the run of decimal digits at position i; returns -1 if there are
  // none.
  auto digits = [&arch](size_t &i) -> int {
    int value = 0;
    int count = 0;
    while (i < arch.size() && arch[i] >= '0' && arch[i] <= '9') {
      value = value * 10 + (arch[i] - '0');
      i++;
      count++;
    }
    return count > 0 ? value : -1;
  };

  if (arch.rfind("sm_", 0) == 0) {
    info.vendor = ArchVendor::NVIDIA;
    size_t i = 3;
    int rev = digits(i);
    if (rev < 0)
      return info;
    info.revision = rev;
    if (i < arch.size()) {
      // The only valid suffix is a single "a".
      if (arch.size() != i + 1 || arch[i] != 'a')
        return info;
      info.arch_specific = true;
    }
    // Family from the exact revision: Volta 70, Turing 75, Ampere 80-87,
    // Ada 89, Hopper 90, Blackwell 100 and up.
    if (rev == 70)
      info.family = ArchFamily::Volta;
    else if (rev == 75)
      info.family = ArchFamily::Turing;
    else if (rev >= 80 && rev <= 87)
      info.family = ArchFamily::Ampere;
    else if (rev == 89)
      info.family = ArchFamily::Ada;
    else if (rev == 90)
      info.family = ArchFamily::Hopper;
    else if (rev >= 100 && rev <= 999)
      info.family = ArchFamily::Blackwell;
    // Revisions outside any known range are not a known architecture.
    if (info.family == ArchFamily::Unknown)
      info.revision = -1;
    return info;
  }

  if (arch.rfind("gfx", 0) == 0) {
    info.vendor = ArchVendor::AMD;
    size_t i = 3;
    int rev = digits(i);
    if (rev < 0)
      return info;
    info.revision = rev;

    // After the digits: an optional single marker letter (gfx90a -> CDNA2,
    // gfx90c -> CDNA1), optionally followed by a feature string ("xnack+",
    // "sramecc+"). Nothing else is a known token.
    char letter = '\0';
    bool letter_only = false;
    if (i < arch.size()) {
      char c = arch[i];
      bool is_alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
      if (!is_alpha)
        return info; // e.g. gfx908x: not a known token
      letter = c;
      letter_only = (i + 1 == arch.size());
      i++;
      if (i < arch.size()) {
        // After the marker letter only a feature string may follow
        // ("xnack+", "sramecc+"): lowercase letters, digits, "+" and "-",
        // and it must contain a "+" or "-" to be a feature string at all.
        std::string suffix = arch.substr(i);
        if (suffix.find_first_not_of(
                "+-0123456789abcdefghijklmnopqrstuvwxyz") !=
                std::string::npos ||
            (suffix.find_first_of("+-") == std::string::npos))
          return info;
      }
    }
    info.arch_specific = (letter == 'a' && letter_only);

    // Family from the revision and the marker letter. A bare trailing letter
    // selects the family (gfx90a -> CDNA2, gfx90c -> CDNA1); a feature string
    // after the marker does not change the family. An unrecognised letter
    // (gfx90b) or junk after the digits matches nothing.
    if (rev == 908)
      info.family = (letter == '\0' || letter == 'a') ? ArchFamily::CDNA1
                                                      : ArchFamily::Unknown;
    else if (rev == 90 && letter == 'a')
      info.family = ArchFamily::CDNA2;
    else if (rev == 90 && letter == 'c')
      info.family = ArchFamily::CDNA1;
    else if (rev >= 940 && rev <= 942)
      info.family = ArchFamily::CDNA3;
    else if (rev >= 1010 && rev <= 1013)
      info.family = ArchFamily::RDNA1;
    else if (rev >= 1030 && rev <= 1036)
      info.family = ArchFamily::RDNA2;
    else if (rev >= 1100 && rev <= 1103)
      info.family = ArchFamily::RDNA3;
    // Nothing matched: not a known architecture.
    if (info.family == ArchFamily::Unknown)
      info.revision = -1;
    return info;
  }

  return info;
}

// Convenience: does the arch string belong to the given family?
inline bool isFamily(const std::string &arch, ArchFamily family) {
  return parseArch(arch).family == family;
}

// NVIDIA predicates.
inline bool isVolta(const std::string &arch) {
  return isFamily(arch, ArchFamily::Volta);
}
inline bool isTuring(const std::string &arch) {
  return isFamily(arch, ArchFamily::Turing);
}
inline bool isAda(const std::string &arch) {
  return isFamily(arch, ArchFamily::Ada);
}
inline bool isHopper(const std::string &arch) {
  return isFamily(arch, ArchFamily::Hopper);
}

// Blackwell comes in three architecture classes. The datacenter parts
// (sm_100, sm_101, sm_103) and Thor (sm_110) implement the tcgen05 tensor
// core instruction family. Consumer Blackwell (sm_120, sm_121) has no
// tcgen05, but does have FP4/FP6/FP8 mma instructions.
inline bool isBlackwell(const std::string &arch) {
  return isFamily(arch, ArchFamily::Blackwell);
}

inline bool isBlackwellDatacenter(const std::string &arch) {
  ArchInfo a = parseArch(arch);
  return a.vendor == ArchVendor::NVIDIA &&
         (a.revision == 100 || a.revision == 101 || a.revision == 103);
}

inline bool isBlackwellThor(const std::string &arch) {
  ArchInfo a = parseArch(arch);
  return a.vendor == ArchVendor::NVIDIA && a.revision == 110;
}

inline bool isBlackwellConsumer(const std::string &arch) {
  ArchInfo a = parseArch(arch);
  return a.vendor == ArchVendor::NVIDIA &&
         (a.revision == 120 || a.revision == 121);
}

// AMD predicates.
inline bool isCDNA1(const std::string &arch) {
  return isFamily(arch, ArchFamily::CDNA1);
}
inline bool isCDNA2(const std::string &arch) {
  return isFamily(arch, ArchFamily::CDNA2);
}
inline bool isCDNA3(const std::string &arch) {
  return isFamily(arch, ArchFamily::CDNA3);
}
inline bool isCDNA(const std::string &arch) {
  return isCDNA1(arch) || isCDNA2(arch) || isCDNA3(arch);
}
inline bool isRDNA2(const std::string &arch) {
  return isFamily(arch, ArchFamily::RDNA2);
}
inline bool isRDNA3(const std::string &arch) {
  return isFamily(arch, ArchFamily::RDNA3);
}

#endif // ARCHITECTURE_H