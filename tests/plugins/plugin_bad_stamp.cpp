// A plugin whose stamp is wrong in one way, chosen by NUMSIM_TEST_BAD_STAMP:
// 1: another ABI version, 2: another build, 3: another material interface size.
#include "numsim-materials/plugin/plugin_abi.h"

namespace nm = numsim::materials;
using policy = nm::material_policy_default;

extern "C" NUMSIM_MATERIALS_PLUGIN_EXPORT nm::plugin::stamp const *numsim_materials_plugin_stamp() noexcept {
  static nm::plugin::stamp const s{[] {
    auto s{nm::plugin::make_stamp<policy>()};
#if NUMSIM_TEST_BAD_STAMP == 1
    s.abi_version += 1;
#elif NUMSIM_TEST_BAD_STAMP == 2
    s.build = "gcc-1 libstdc++-abi1";
#else
    s.interface_size += 8;
#endif
    return s;
  }()};
  return &s;
}

extern "C" NUMSIM_MATERIALS_PLUGIN_EXPORT int numsim_materials_plugin_register(void *) noexcept { return 0; }
