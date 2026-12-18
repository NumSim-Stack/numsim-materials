#include "numsim-materials/materials/neo_hooke.h"
#include "numsim-materials/plugin/plugin.h"

namespace nm = numsim::materials;

// built with a wider SIMD target than the host: tmech aligns and pads its tensors differently
NUMSIM_MATERIALS_PLUGIN(nm::material_policy_default, reg) {
  reg.add<nm::neo_hooke<nm::material_policy_default>>("plugin_wide_simd");
}
