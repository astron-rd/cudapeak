#include "Architecture.h"

#include <iostream>
#include <string>

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "FAIL " << #cond << " at line " << __LINE__ << std::endl;   \
      failures++;                                                              \
    }                                                                          \
  } while (0)

int main() {
  int failures = 0;

  // NVIDIA: exact revisions.
  CHECK(isVolta("sm_70"));
  CHECK(isTuring("sm_75"));
  CHECK(isAda("sm_89"));
  CHECK(isHopper("sm_90"));
  CHECK(isHopper("sm_90a"));
  CHECK(isBlackwell("sm_100"));
  CHECK(isBlackwell("sm_100a"));
  CHECK(isBlackwell("sm_120"));
  CHECK(isBlackwell("sm_121a"));
  CHECK(!isVolta("sm_75"));
  CHECK(!isTuring("sm_89"));
  CHECK(!isAda("sm_90"));
  CHECK(!isHopper("sm_89"));
  CHECK(!isBlackwell("sm_89"));

  // Blackwell classes.
  CHECK(isBlackwellDatacenter("sm_100"));
  CHECK(isBlackwellDatacenter("sm_101"));
  CHECK(isBlackwellDatacenter("sm_103"));
  CHECK(!isBlackwellDatacenter("sm_110"));
  CHECK(!isBlackwellDatacenter("sm_120"));
  CHECK(isBlackwellThor("sm_110"));
  CHECK(isBlackwellThor("sm_110a"));
  CHECK(!isBlackwellThor("sm_100"));
  CHECK(isBlackwellConsumer("sm_120"));
  CHECK(isBlackwellConsumer("sm_121"));
  CHECK(!isBlackwellConsumer("sm_110"));

  // The Blackwell family range boundary: 100..999 matches, 1000 does not.
  CHECK(isBlackwell("sm_105"));
  CHECK(isBlackwell("sm_999"));
  CHECK(!isBlackwell("sm_1000"));

  // Exact token matching, not substrings.
  CHECK(!isHopper("sm_900"));
  CHECK(!isHopper("sm_90a0"));
  CHECK(!isAda("sm_890"));
  CHECK(!isVolta("sm_700"));
  CHECK(!isBlackwell("sm_1200"));

  // Garbage and empty strings are unknown, never a false positive.
  CHECK(!isVolta(""));
  CHECK(!isHopper("garbage"));
  CHECK(!isBlackwell("sm_"));
  CHECK(!isHopper("sm_90x"));
  CHECK(!isHopper("sm_9x"));

  // AMD: exact revisions and the letter suffix.
  CHECK(isCDNA1("gfx908"));
  CHECK(isCDNA1("gfx90c"));
  CHECK(isCDNA2("gfx90a"));
  CHECK(isCDNA3("gfx940"));
  CHECK(isCDNA3("gfx941"));
  CHECK(isCDNA3("gfx942"));
  CHECK(isCDNA("gfx908"));
  CHECK(isCDNA("gfx90a"));
  CHECK(isCDNA("gfx942"));
  CHECK(!isCDNA("gfx1030"));
  CHECK(isRDNA2("gfx1030"));
  CHECK(isRDNA2("gfx1031"));
  CHECK(isRDNA2("gfx1032"));
  CHECK(isRDNA3("gfx1100"));
  CHECK(isRDNA3("gfx1101"));
  CHECK(isRDNA3("gfx1102"));
  CHECK(!isRDNA3("gfx1030"));
  CHECK(!isRDNA2("gfx1101"));

  // AMD exact matching: gfx90a must not be confused with gfx9000.
  CHECK(!isCDNA2("gfx9000"));
  CHECK(!isCDNA2("gfx90"));
  CHECK(!isCDNA1("gfx9080"));
  // An unrecognised marker letter is not a known architecture.
  CHECK(!isCDNA2("gfx90b"));
  CHECK(!isCDNA1("gfx908x"));

  // AMD feature suffixes do not change the family. hipDeviceProp_t::
  // gcnArchName separates features with ":" (gfx90a:sramecc+:xnack-); the
  // rocWMMA sample form uses "-".
  CHECK(isCDNA1("gfx908:xnack-"));
  CHECK(isCDNA2("gfx90a:sramecc+:xnack-"));
  CHECK(isCDNA3("gfx942:sramecc+:xnack-"));
  CHECK(isCDNA2("gfx90a-sramecc+xnack"));
  CHECK(!isCDNA2("gfx90a:JUNK"));
  CHECK(!isCDNA2("gfx90a:"));

  // Vendor separation: an NVIDIA string is never an AMD family and vice
  // versa.
  CHECK(!isCDNA2("sm_90"));
  CHECK(!isRDNA3("sm_110"));
  CHECK(!isVolta("gfx908"));
  CHECK(!isHopper("gfx940"));

  if (failures == 0) {
    std::cout << "All architecture tests passed" << std::endl;
    return 0;
  }
  std::cerr << failures << " architecture tests failed" << std::endl;
  return 1;
}