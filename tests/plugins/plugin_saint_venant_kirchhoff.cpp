#include "numsim-materials/materials/saint_venant_kirchhoff.h"
#include "numsim-materials/plugin/plugin.h"

namespace nm = numsim::materials;

NUMSIM_MATERIALS_PLUGIN(nm::material_policy_default, reg) {
  reg.add<nm::saint_venant_kirchhoff<nm::material_policy_default>>("plugin_saint_venant_kirchhoff");
}
