#include "numsim-materials/materials/neo_hooke.h"
#include "numsim-materials/plugin/plugin.h"

namespace nm = numsim::materials;

// one name twice in one plugin
NUMSIM_MATERIALS_PLUGIN(nm::material_policy_default, reg) {
  reg.add<nm::neo_hooke<nm::material_policy_default>>("plugin_twice");
  reg.add<nm::neo_hooke<nm::material_policy_default>>("plugin_twice");
}
