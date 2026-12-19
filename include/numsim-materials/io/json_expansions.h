#ifndef NUMSIM_MATERIALS_JSON_EXPANSIONS_H
#define NUMSIM_MATERIALS_JSON_EXPANSIONS_H

#include <algorithm>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "numsim-materials/io/json_substitute.h"
#include "numsim-materials/io/orientation_phases.h"

namespace numsim::materials {

/// Deck entry types that stand for several plain entries: create_from_json expands them before creating
/// anything, so the graph holds only ordinary materials. One generated entry carries the entry's name.
template <typename JsonType>
class json_expansion_registry {
public:
  using expand_fn = std::function<std::vector<JsonType>(JsonType const &)>;

  static json_expansion_registry &instance() {
    static json_expansion_registry registry;
    return registry;
  }

  json_expansion_registry &add(std::string type, expand_fn fn, std::vector<std::string> keys = {}) {
    m_expansions.insert_or_assign(std::move(type), expansion{std::move(fn), std::move(keys)});
    return *this;
  }

  [[nodiscard]] bool contains(std::string const &type) const { return m_expansions.contains(type); }

  [[nodiscard]] std::vector<JsonType> expand(std::string const &type, JsonType const &entry,
                                                  bool reject_unknown_keys = false) const {
    auto const it{m_expansions.find(type)};
    if (it == m_expansions.end())
      throw std::invalid_argument("json_expansion_registry: no expansion '" + type + "'");
    auto const &[fn, keys] = it->second;
    if (reject_unknown_keys) {
      if (keys.empty())
        throw std::invalid_argument("strict JSON validation requires a list of input keys for expansion '" + type + "'");
      json_adapter<JsonType>::for_each_key(entry, [&](std::string const& key) {
        if (key != "type" && !std::ranges::contains(keys, key))
          throw std::invalid_argument("unknown parameter '" + key + "' in " + type);
      });
    }
    return fn(entry);
  }

  [[nodiscard]] std::vector<std::string> registered_types() const {
    std::vector<std::string> types;
    for (auto const &[type, fn] : m_expansions)
      types.push_back(type);
    return types;
  }

private:
  struct expansion {
    expand_fn fn;
    std::vector<std::string> keys;
  };

  json_expansion_registry() {
    add("orientation_phases", &expand_orientation_phases<JsonType>,
        {"name", "kernel", "strain_source", "matrix", "matrix_stress", "fraction_source",
         "orientation", "per_direction", "stress", "precision", "phase", "fraction_property",
         "matrix_tangent", "tangent", "localisation", "matrix_used_tangent", "tolerance", "max_passes"});
  }

  std::map<std::string, expansion> m_expansions;
};

} // namespace numsim::materials

#endif // NUMSIM_MATERIALS_JSON_EXPANSIONS_H
