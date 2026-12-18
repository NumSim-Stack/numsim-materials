#include "odr_law.h"
#include "numsim-materials/plugin/plugin.h"

namespace nm = numsim::materials;

#ifndef NUMSIM_TEST_ODR_NAME
#define NUMSIM_TEST_ODR_NAME (NUMSIM_TEST_ODR == 2 ? "demo_b" : "demo_a")
#endif

// Registers demo::law, which another plugin defines too, under a name of its own.
NUMSIM_MATERIALS_PLUGIN(nm::material_policy_default, reg) {
  reg.add<demo::law<nm::material_policy_default>>(NUMSIM_TEST_ODR_NAME);
}
