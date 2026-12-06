// Without an Abaqus host the fatal path must still end the program: the default
// handler finds no XIT and aborts.
#include <gtest/gtest.h>

#include "numsim-materials/umat/errors.h"

TEST(AbaqusXit, WithoutAHostTheFatalPathAborts) {
  EXPECT_DEATH(numsim::materials::umat::abaqus_xit_handler("numsim xit probe"),
               "numsim xit probe");
}
