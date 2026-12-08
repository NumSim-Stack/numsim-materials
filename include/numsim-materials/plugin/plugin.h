#ifndef NUMSIM_MATERIALS_PLUGIN_PLUGIN_H
#define NUMSIM_MATERIALS_PLUGIN_PLUGIN_H

#include "numsim-materials/plugin/plugin_abi.h"

/// Turns a translation unit into a material plugin for `TRAITS`: exports the stamp the loader checks and the
/// registration function, and opens the body that registers the materials.
///
///   NUMSIM_MATERIALS_PLUGIN(numsim::materials::material_policy_default, reg) {
///     reg.add<my_material<numsim::materials::material_policy_default>>("my_material");
///   }
///
/// Use it once per plugin, in the global namespace.
#define NUMSIM_MATERIALS_PLUGIN(TRAITS, REGISTRAR)                                                              \
  static void numsim_materials_plugin_body(::numsim::materials::plugin::registrar<TRAITS> &REGISTRAR);         \
  extern "C" NUMSIM_MATERIALS_PLUGIN_EXPORT ::numsim::materials::plugin::stamp const *                         \
  numsim_materials_plugin_stamp() noexcept {                                                                    \
    static ::numsim::materials::plugin::stamp const s{::numsim::materials::plugin::make_stamp<TRAITS>()};      \
    return &s;                                                                                                  \
  }                                                                                                             \
  extern "C" NUMSIM_MATERIALS_PLUGIN_EXPORT int numsim_materials_plugin_register(void *host_registrar) noexcept { \
    return ::numsim::materials::plugin::run_registration<TRAITS>(host_registrar, &numsim_materials_plugin_body); \
  }                                                                                                             \
  static void numsim_materials_plugin_body(::numsim::materials::plugin::registrar<TRAITS> &REGISTRAR)

#endif // NUMSIM_MATERIALS_PLUGIN_PLUGIN_H
