#include "numsim-materials/materials/neo_hooke.h"
#include "numsim-materials/plugin/plugin.h"

namespace nm = numsim::materials;

// Built with hidden visibility and, under clang, with the assumption of unique vtables: its type information is
// private, and the probe must notice where that matters.
NUMSIM_MATERIALS_PLUGIN(nm::material_policy_default, reg) {
  reg.add<nm::neo_hooke<nm::material_policy_default>>("plugin_hidden");
}
