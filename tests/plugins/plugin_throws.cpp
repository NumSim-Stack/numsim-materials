#include <stdexcept>
#include "numsim-materials/plugin/plugin.h"

NUMSIM_MATERIALS_PLUGIN(numsim::materials::material_policy_default, reg) {
  (void)reg;
  throw std::runtime_error("the registration code failed");
}
