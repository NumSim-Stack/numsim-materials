#include "numsim-materials/plugin/plugin.h"

NUMSIM_MATERIALS_PLUGIN(numsim::materials::material_policy_default, reg) {
  (void)reg;
  throw 42; // not derived from std::exception
}
