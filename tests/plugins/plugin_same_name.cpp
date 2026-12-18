#include "numsim-materials/materials/neo_hooke.h"
#include "numsim-materials/plugin/plugin.h"

namespace nm = numsim::materials;

// the name of plugin_neo_hooke: a conflict between two different plugins
NUMSIM_MATERIALS_PLUGIN(nm::material_policy_default, reg) {
  reg.add<nm::neo_hooke<nm::material_policy_default>>("plugin_neo_hooke");
}
