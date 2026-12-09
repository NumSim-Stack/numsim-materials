// A plugin whose stamp is wrong in one way, chosen by NUMSIM_TEST_BAD_STAMP:
// 1: another ABI version and nothing else valid, 2: another build, 3: another layout, 4: other library versions,
// 5: another number of layout entries, 6: another interface version.
#include <array>

#include "numsim-materials/plugin/plugin_abi.h"

namespace nm = numsim::materials;
using policy = nm::material_policy_default;

namespace {

nm::plugin::stamp bad_stamp() {
  static nm::plugin::stamp_storage<policy> const storage;
  auto s{storage.value};
#if NUMSIM_TEST_BAD_STAMP == 1
  // a stamp of another version has no meaning beyond its version: the loader must not read the rest
  s.abi_version += 1;
  s.struct_size = 1;
  s.build = nullptr;
  s.traits = nullptr;
  s.versions = nullptr;
  s.layout = nullptr;
  s.layout_count = 1000;
#elif NUMSIM_TEST_BAD_STAMP == 2
  s.build = "gcc-1 libstdc++-abi1";
#elif NUMSIM_TEST_BAD_STAMP == 3
  static auto table{[&] {
    std::array<nm::plugin::layout_entry, nm::plugin::layout_entry_count> t{};
    std::copy_n(s.layout, t.size(), t.begin());
    t[12].size += 8; // the factory
    return t;
  }()};
  s.layout = table.data();
#elif NUMSIM_TEST_BAD_STAMP == 4
  s.versions = "numsim-materials 0.0.0, numsim-core 0.0.0, tmech 0.0.0";
#elif NUMSIM_TEST_BAD_STAMP == 5
  s.layout_count -= 1;
#else
  s.interface_version += 1;
#endif
  return s;
}

} // namespace

extern "C" NUMSIM_MATERIALS_PLUGIN_EXPORT nm::plugin::stamp const *numsim_materials_plugin_stamp() noexcept {
  static nm::plugin::stamp const s{bad_stamp()};
  return &s;
}

extern "C" NUMSIM_MATERIALS_PLUGIN_EXPORT int numsim_materials_plugin_register(void *) noexcept { return 0; }
