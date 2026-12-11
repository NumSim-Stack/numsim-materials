// A plugin whose probe misreports, chosen by NUMSIM_TEST_BAD_PROBE: 1: a type index of another type, 2: the probe
// cannot run.
#include <stdexcept>
#include <typeindex>

#include "numsim-materials/materials/neo_hooke.h"
#include "numsim-materials/plugin/plugin_abi.h"

namespace nm = numsim::materials;
using policy = nm::material_policy_default;

extern "C" NUMSIM_MATERIALS_PLUGIN_EXPORT nm::plugin::stamp const *numsim_materials_plugin_stamp() noexcept {
  static nm::plugin::stamp_storage<policy> const s;
  return &s.value;
}

extern "C" NUMSIM_MATERIALS_PLUGIN_EXPORT int numsim_materials_plugin_probe(void *host_probe) noexcept {
  return nm::plugin::run_probe<policy>(host_probe, [](nm::plugin::probe_data<policy> &p) {
#if NUMSIM_TEST_BAD_PROBE == 1
    nm::plugin::fill_probe(p);
    p.tensor_type = std::type_index{typeid(int)};
#else
    (void)p;
    throw std::runtime_error{"no probe"};
#endif
  });
}

extern "C" NUMSIM_MATERIALS_PLUGIN_EXPORT int numsim_materials_plugin_register(void *host_registrar) noexcept {
  return nm::plugin::run_registration<policy>(
      host_registrar, [](nm::plugin::registrar<policy> &r) { r.add<nm::neo_hooke<policy>>("plugin_bad_probe"); });
}
