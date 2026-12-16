// Exports a valid stamp and, by NUMSIM_TEST_STAMP_ONLY, lacks one of the other entry points:
// 1: no registration function, 2: no probe, 3: a stamp function that returns null.
#include "numsim-materials/plugin/plugin_abi.h"

namespace nm = numsim::materials;

extern "C" NUMSIM_MATERIALS_PLUGIN_EXPORT nm::plugin::stamp const *numsim_materials_plugin_stamp() noexcept {
#if NUMSIM_TEST_STAMP_ONLY == 3
  return nullptr;
#else
  static nm::plugin::stamp_storage<nm::material_policy_default> const s;
  return &s.value;
#endif
}

#if NUMSIM_TEST_STAMP_ONLY != 1
extern "C" NUMSIM_MATERIALS_PLUGIN_EXPORT int numsim_materials_plugin_register(void *) noexcept { return 0; }
#endif
