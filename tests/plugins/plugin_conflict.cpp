#include "numsim-materials/materials/neo_hooke.h"
#include "numsim-materials/materials/saint_venant_kirchhoff.h"
#include "numsim-materials/plugin/plugin.h"

namespace nm = numsim::materials;

// "neo_hooke" is built in: the whole plugin must be refused, "plugin_conflict_fresh" included.
NUMSIM_MATERIALS_PLUGIN(nm::material_policy_default, reg) {
  reg.add<nm::saint_venant_kirchhoff<nm::material_policy_default>>("plugin_conflict_fresh");
  reg.add<nm::neo_hooke<nm::material_policy_default>>("neo_hooke");
}
