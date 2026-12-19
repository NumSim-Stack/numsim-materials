#ifndef JSON_MATERIAL_FACTORY_H
#define JSON_MATERIAL_FACTORY_H

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "numsim-materials/core/material_context.h"
#include "numsim-materials/core/object_store.h"
#include "numsim-materials/io/json_expansions.h"
#include "numsim-materials/io/json_parameter_converter.h"
#include "numsim-materials/io/object_readers.h"

namespace numsim::materials {

struct json_creation_options {
  bool reject_unknown_keys{false};
  std::function<void(std::string const&, std::vector<std::string> const&)> defaults;
};

namespace detail {

/// Edit distance, stopping with cap + 1 as soon as a row cannot get below the cap.
inline std::size_t edit_distance(std::string_view a, std::string_view b,
                                 std::size_t cap) {
  if (a.size() > b.size()) std::swap(a, b);
  if (b.size() - a.size() > cap) return cap + 1;

  std::vector<std::size_t> prev(a.size() + 1), curr(a.size() + 1);
  for (std::size_t i = 0; i <= a.size(); ++i) prev[i] = i;

  for (std::size_t j = 1; j <= b.size(); ++j) {
    curr[0] = j;
    for (std::size_t i = 1; i <= a.size(); ++i)
      curr[i] = std::min({prev[i] + 1, curr[i - 1] + 1,
                          prev[i - 1] + (a[i - 1] == b[j - 1] ? 0 : 1)});
    if (*std::min_element(curr.begin(), curr.end()) > cap) return cap + 1;
    prev = curr;
  }
  return prev[a.size()];
}

/// "Did you mean 'x'?" for the closest registered type, or the full list when nothing is close.
inline std::string suggest_type(const std::vector<std::string>& known,
                                const std::string& given) {
  if (known.empty())
    return "No material types are registered -- did you call "
           "register_default_materials<policy>()?";

  const std::size_t cap = std::max<std::size_t>(2, given.size() / 3); // a third of the name may differ
  const auto distance = [&](const std::string& k) { return edit_distance(k, given, cap); };
  if (const auto best = std::ranges::min_element(known, {}, distance); distance(*best) <= cap)
    return "Did you mean '" + *best + "'?";

  auto sorted = known;
  std::ranges::sort(sorted);
  return std::accumulate(sorted.begin(), sorted.end(), std::string{"Registered types are:"},
                         [](std::string all, const std::string& k) { return std::move(all) + " " + k; }) + ".";
}

template<typename Traits, typename JsonType>
material_interface<Traits>& create_expanded(material_context<Traits>& ctx, const JsonType& json,
                                            const std::string& type, const std::string& where, json_creation_options const& options);

} // namespace detail

/// Create a material from a JSON object using the factory registry.
///
/// Reads "type" from JSON, looks up the schema from the factory,
/// converts JSON parameters via the visitor pattern, and creates
/// the material in the given context.
///
/// Usage:
///   register_default_materials<policy>();
///   for (auto& mat : json["materials"])
///     create_from_json(ctx, mat);
///   ctx.finalize();
template<typename Traits, typename JsonType>
material_interface<Traits>& create_from_json(
    material_context<Traits>& ctx,
    const JsonType& json, json_creation_options const& options = {})
{
  using parameter_handler = typename Traits::ParameterHandler;
  using adapter = json_adapter<JsonType>;
  using factory_type = typename object_store<Traits>::factory_type;

  auto& factory = factory_type::instance();

  // which entry of the document an error is about: every message below carries it
  std::string where{" (entry has no \"name\" either)"};
  if (adapter::contains(json, "name")) {
    const JsonType name_value = adapter::at(json, "name"); // by value: GCC 14 flags the reference as dangling
    where = adapter::is_string(name_value)
                ? " (material \"" + adapter::template get<std::string>(name_value) + "\")"
                : " (entry whose \"name\" is not a string)";
  }
  const auto located = [&where](const std::exception& e) {
    std::string msg{e.what()};
    return msg.find(where) == std::string::npos ? msg + where : msg;
  };

  if (!adapter::contains(json, "type"))
    throw std::runtime_error(
        "create_from_json: no \"type\" key" + where +
        ". Every material entry needs a \"type\" naming a registered "
        "material.");

  auto type_name = adapter::template get<std::string>(adapter::at(json, "type"));

  const auto& expansions = json_expansion_registry<JsonType>::instance();
  if (expansions.contains(type_name))
    return detail::create_expanded(ctx, json, type_name, where, options);

  if (!factory.contains(type_name)) { // almost always a typo: offer the closest registered name
    auto known = factory.registered_types();
    std::ranges::copy(expansions.registered_types(), std::back_inserter(known));
    throw std::runtime_error("create_from_json: unknown material type '" +
                             type_name + "'" + where + ". " +
                             detail::suggest_type(known, type_name));
  }

  auto schema = factory.schema(type_name);

  parameter_handler params;
  try { // reader failures and the material's own checks name the entry too
    auto readers = make_default_json_registry<JsonType>();
    readers.reject_unknown_keys = options.reject_unknown_keys;
    add_object_readers<Traits>(readers); // "kernel", "shapes": objects with their own schema
    json_to_parameters(json, schema, params, readers);
    if (options.defaults) {
      std::vector<std::string> names;
      for (auto const& [key, parameter] : schema)
        if (!adapter::contains(json, key) && params.contains(key)) names.push_back(key);
      options.defaults(params.template get<std::string>("name"), names);
    }
    return ctx.create(type_name, params);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(located(e));
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(located(e));
  }
}


namespace detail {

/// The entries of a registered expansion, created in turn; the one named like the entry is returned.
template<typename Traits, typename JsonType>
material_interface<Traits>& create_expanded(material_context<Traits>& ctx, const JsonType& json,
                                            const std::string& type, const std::string& where, json_creation_options const& options) {
  if (options.reject_unknown_keys && type == "orientation_phases") {
    static const std::unordered_set<std::string> keys{
      "type", "name", "kernel", "strain_source", "matrix", "matrix_stress", "fraction_source",
      "orientation", "per_direction", "stress", "precision", "phase", "fraction_property",
      "matrix_tangent", "tangent", "localisation", "matrix_used_tangent", "tolerance", "max_passes"};
    json_adapter<JsonType>::for_each_key(json, [&](std::string const& key) {
      if (!keys.contains(key))
        throw std::invalid_argument("unknown parameter '" + key + "' in orientation_phases" + where);
    });
  }
  std::vector<JsonType> entries;
  try {
    entries = json_expansion_registry<JsonType>::instance().expand(type, json);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string{e.what()} + where);
  }
  const std::string name = json.contains("name") ? json.at("name").template get<std::string>() : std::string{};
  const std::string from = " (from " + type + " \"" + name + "\")";
  material_interface<Traits>* head = nullptr;
  for (const auto& entry : entries) {
    try {
      auto& material = create_from_json(ctx, entry, options);
      if (material.name() == name) head = &material;
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument(e.what() + from);
    } catch (const std::runtime_error& e) {
      throw std::runtime_error(e.what() + from);
    }
  }
  if (!head)
    throw std::invalid_argument("create_from_json: expansion '" + type + "' made no entry named like itself" + where);
  return *head;
}

} // namespace detail

} // namespace numsim::materials

#endif // JSON_MATERIAL_FACTORY_H
