#include "odr_law.h"
#include "numsim-materials/plugin/plugin.h"

namespace nm = numsim::materials;

// Registers demo::law, which another plugin defines too, under a name of its own.
NUMSIM_MATERIALS_PLUGIN(nm::material_policy_default, reg) {
#if NUMSIM_TEST_ODR == 2
  reg.add<demo::law<nm::material_policy_default>>("demo_b");
#else
  reg.add<demo::law<nm::material_policy_default>>("demo_a");
#endif
}
