#include "numsim-materials/default_materials.h"
#include "numsim-materials/materials/constant_scalar.h"
#include "numsim-materials/plugin/plugin.h"

namespace nm = numsim::materials;

// registers for another traits policy than the host loads
NUMSIM_MATERIALS_PLUGIN(nm::material_policy_2d, reg) {
  reg.add<nm::constant_scalar<nm::material_policy_2d>>("plugin_constant_scalar_2d");
}
