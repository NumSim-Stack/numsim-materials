#ifndef NUMSIM_MATERIALS_REPORT_REPORT_PLUGINS_H
#define NUMSIM_MATERIALS_REPORT_REPORT_PLUGINS_H

#include <algorithm>
#include <string>

#include <nlohmann/json.hpp>
#include "numsim-materials/core/traits.h"
#include "numsim-materials/plugin/plugin_loader.h"
#include "numsim-materials/report/report_spec.h"
#include "numsim-materials/umat/json_model.h"

namespace numsim::materials::report {

/// Loads the "plugins" of a resolved report document into the factory of `Traits`, after the built-in materials so
/// that their names conflict; call it before the model is built. Returns {"file", "materials"} per plugin, once per
/// file (its canonical path); a failure throws the loader's plugin::error.
template <typename Traits = material_policy_default>
nlohmann::json load_plugins(nlohmann::json const &doc) {
  umat::ensure_materials_registered<Traits>();
  auto out = nlohmann::json::array();
  for (auto const &file : doc.value("plugins", nlohmann::json::array())) {
    auto const loaded{plugin::load_plugin<Traits>(detail::utf8_path(file.get<std::string>()))};
    nlohmann::json const record{{"file", detail::utf8_text(loaded.path())}, {"materials", loaded.materials()}};
    if (std::find(out.begin(), out.end(), record) == out.end())
      out.push_back(record);
  }
  return out;
}

} // namespace numsim::materials::report

#endif // NUMSIM_MATERIALS_REPORT_REPORT_PLUGINS_H
