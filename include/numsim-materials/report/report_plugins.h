#ifndef NUMSIM_MATERIALS_REPORT_REPORT_PLUGINS_H
#define NUMSIM_MATERIALS_REPORT_REPORT_PLUGINS_H

#include <string>

#include <nlohmann/json.hpp>
#include "numsim-materials/core/traits.h"
#include "numsim-materials/plugin/plugin_loader.h"
#include "numsim-materials/report/report_spec.h"

namespace numsim::materials::report {

/// Loads the "plugins" of a resolved report document into the factory of `Traits`; call it before the model is
/// built. Returns {"file", "materials"} per plugin; a failure throws the loader's plugin::error.
template <typename Traits = material_policy_default>
nlohmann::json load_plugins(nlohmann::json const &doc) {
  auto out = nlohmann::json::array();
  for (auto const &file : doc.value("plugins", nlohmann::json::array())) {
    auto const loaded{plugin::load_plugin<Traits>(detail::utf8_path(file.get<std::string>()))};
    out.push_back({{"file", file}, {"materials", loaded.materials()}});
  }
  return out;
}

} // namespace numsim::materials::report

#endif // NUMSIM_MATERIALS_REPORT_REPORT_PLUGINS_H
