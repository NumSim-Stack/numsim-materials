// With an Abaqus host the fatal path ends the analysis through the host's
// XIT, under the name the host's Fortran compiler gives it. This executable
// plays the host.
#include <gtest/gtest.h>

#include <cstdlib>

#include "numsim-materials/umat/errors.h"

#if defined(_MSC_VER)
extern "C" void XIT(void) { std::_Exit(42); }
#elif !defined(__APPLE__)
extern "C" void xit_(void) { std::_Exit(42); }
#endif

TEST(AbaqusXit, WithAHostTheFatalPathCallsXit) {
#if defined(__APPLE__)
  GTEST_SKIP() << "Abaqus does not run on macOS";
#else
  EXPECT_EXIT(numsim::materials::umat::abaqus_xit_handler("numsim xit probe"),
              testing::ExitedWithCode(42), "numsim xit probe");
#endif
}
