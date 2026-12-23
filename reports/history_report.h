#pragma once

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "history_finite.h"
#include "history_native.h"
#include "history_scalar.h"
#include "numsim-materials/postprocessing/property_console_logger.h"
#include "numsim-materials/report/case_runner.h"
#include "numsim-materials/report/report_plugins.h"

namespace history_report {
namespace nm = numsim::materials;
namespace report = nm::report;
using json = nlohmann::json;
using policy = nm::material_policy_default;
using point_type = nm::material_point<policy>;
using report::detail::require_known_keys;

inline double number(json const &v) {
  if (!v.is_number() || !std::isfinite(v.get<double>()))
    throw std::invalid_argument("expected a finite number");
  return v.get<double>();
}

inline std::vector<double> components(json const &v, std::size_t width) {
  if (!v.is_array() || v.size() != width)
    throw std::invalid_argument("expected " + std::to_string(width) + " components");
  std::vector<double> result;
  for (auto const &x : v)
    result.push_back(number(x));
  return result;
}

// Across processes use named, finite JSON values for the supported history types.
// Include the driver's accepted inputs so stress control resumes at the same strain or F.
inline json history(point_type &point, json const *seed = nullptr, bool restart = false) {
  if (seed && !seed->is_object())
    throw std::invalid_argument("history must be an object");
  json result = json::object();
  std::size_t matched = 0;
  for (auto *prop : point.context().property_execution_order()) {
    if (!prop->is_history())
      continue;
    auto const &id = prop->traits().id;
    auto const name = id.owner + "::" + id.name;
    bool const supplied = seed && seed->contains(name);
    auto const *owner = supplied ? point.context().find(id.owner) : nullptr;
    auto const *deformation = dynamic_cast<nm::external_deformation_gradient_source<policy> const *>(owner);
    if (supplied) {
      if (!restart && (dynamic_cast<nm::external_strain_source<policy> const *>(owner) ||
                       dynamic_cast<nm::external_scalar_source<policy> const *>(owner) || deformation))
        throw std::invalid_argument("initial_history cannot override load sources");
      ++matched;
    }
    if (auto *scalar = dynamic_cast<nm::history_property<double> *>(prop)) {
      if (supplied)
        scalar->old_value() = number(seed->at(name));
      result[name] = scalar->old_value();
    } else if (auto *tensor = dynamic_cast<nm::history_property<point_type::tensor2> *>(prop)) {
      if (supplied) {
        auto const values = components(seed->at(name), restart ? 9 : 6);
        auto const value = report::parse_tensor<double>(values);
        if (deformation) {
          auto const J = tmech::det(value);
          if (!std::isfinite(J) || J <= 0)
            throw std::invalid_argument("checkpoint det F must be positive and finite");
        }
        tensor->old_value() = value;
      }
      for (auto [i, j] : nm::full_indices)
        result[name].push_back(tensor->old_value()(i, j));
    } else {
      throw std::invalid_argument("unsupported history type for " + name);
    }
  }
  if (seed) {
    if (matched != seed->size() || (restart && matched != result.size()))
      throw std::invalid_argument("history does not match the material point");
    point.reset();
  }
  return result;
}

struct target {
  double time;
  std::vector<double> value;
};

inline target parse_target(json const &step, std::size_t width) {
  return {number(step.at("time")), components(step.at("value"), width)};
}

inline void check_finite(json const &v) {
  if (v.is_number_float() && !std::isfinite(v.get<double>()))
    throw nm::cutback_error("nonfinite material response");
  if (v.is_structured())
    for (auto const &element : v)
      check_finite(element);
}

inline std::set<std::string> const diagnostics{"state", "tangent", "yield", "dissipation", "return_map_iterations"};

struct request {
  json identity;
  target start;
  std::vector<target> steps;
  int max_cutbacks;
  std::set<std::string> outputs;
  bool finite;

  explicit request(json const &doc) {
    require_known_keys(doc, {"schema_version", "model", "point", "plugins", "control", "stress_components", "units", "steps",
                             "initial_history", "checkpoint", "outputs", "max_cutbacks"});
    if (report::detail::as_count(doc.at("schema_version"), "schema_version", 1) != 1)
      throw std::invalid_argument("unsupported history schema_version");
    auto const &control = doc.at("control");
    finite = control == "deformation" || control == "mixed_deformation";
    if (!finite && control != "strain" && control != "stress" && control != "mixed" && control != "scalar_strain")
      throw std::invalid_argument("unsupported control");
    bool const mixed = control == "mixed" || control == "mixed_deformation";
    if (!mixed && doc.contains("stress_components"))
      throw std::invalid_argument("stress_components requires mixed control");
    auto const tensor_width = finite ? nm::full_components.size() : nm::symmetric_components.size();
    if (mixed) {
      if (!doc.contains("stress_components"))
        throw std::invalid_argument("mixed control requires stress_components");
      auto const &names = doc.at("stress_components");
      if (!names.is_array() || names.empty() || names.size() >= tensor_width)
        throw std::invalid_argument(finite ? "stress_components must be an array of one to eight component names"
                                           : "stress_components must be an array of one to five component names");
    }
    auto const width = control == "scalar_strain" ? 1u : tensor_width;
    auto const &units = doc.at("units");
    require_known_keys(units, {"time", "strain", "stress"});
    for (auto const *key : {"time", "strain", "stress"})
      if (units.at(key).get<std::string>().find_first_not_of(" \t\r\n") == std::string::npos)
        throw std::invalid_argument("empty unit");
    if (units.at("strain") != "1")
      throw std::invalid_argument("expected dimensionless strain (1)");
    max_cutbacks = report::detail::count(doc, "max_cutbacks", 0, 0);
    if (max_cutbacks > 12)
      throw std::invalid_argument("max_cutbacks exceeds 12");
    if (doc.contains("outputs")) {
      if (!doc.at("outputs").is_array())
        throw std::invalid_argument("expected an outputs array");
      for (auto const &entry : doc.at("outputs")) {
        auto const name = entry.get<std::string>();
        if (!diagnostics.contains(name) || !outputs.insert(name).second)
          throw std::invalid_argument("unknown or duplicate output " + name);
      }
    } else {
      outputs = diagnostics;
    }

    for (auto const *key : {"schema_version", "model", "point", "control", "stress_components", "units", "plugins"})
      if (doc.contains(key))
        identity[key] = doc.at(key);
    start = {0, std::vector<double>(width)};
    if (finite) {
      auto const names = finite_history::stress_components(doc);
      for (std::size_t a = 0; a < nm::full_indices.size(); ++a) {
        auto const [i, j] = nm::full_indices[a];
        if (i == j && std::ranges::find(names, nm::full_components[a]) == names.end())
          start.value[a] = 1;
      }
    }
    if (doc.contains("checkpoint")) {
      auto const &cp = doc.at("checkpoint");
      require_known_keys(cp, {"identity", "time", "value", "history"});
      if (doc.contains("initial_history") || cp.at("identity") != identity)
        throw std::invalid_argument("checkpoint conflicts with request");
      start = parse_target(cp, width);
      if (start.time < 0)
        throw std::invalid_argument("negative checkpoint time");
    }
    auto const &path = doc.at("steps");
    if (!path.is_array() || path.empty())
      throw std::invalid_argument("expected a nonempty steps array");
    double previous = start.time;
    for (auto const &step : path) {
      require_known_keys(step, {"time", "value"});
      steps.push_back(parse_target(step, width));
      if (steps.back().time <= previous)
        throw std::invalid_argument("step times must increase strictly from the start time");
      previous = steps.back().time;
    }
  }
};

// Retry a complete requested interval. Substeps are provisional until its endpoint
// converges. A failed retry restores both the internal state and the load sources.
template<class Adapter>
bool advance(Adapter &adapter, request const &req, target const &from, target const &to, json &result) {
  auto &point = adapter.point();
  auto const saved = point.checkpoint();
  for (int level = 0; ; ++level) {
    auto previous = from;
    int const n = 1 << level;
    auto rows = json::array();
    json attempt;
    try {
      for (int i = 1; i <= n; ++i) {
        double const fraction = static_cast<double>(i) / n;
        auto next = to;
        next.time = std::lerp(from.time, to.time, fraction);
        attempt = {{"time", next.time}, {"cutbacks", level}, {"converged", false}, {"iterations", nullptr}};
        if (next.time <= previous.time)
          throw nm::fatal_error("cutback below time resolution");
        for (std::size_t j = 0; j < next.value.size(); ++j)
          next.value[j] = std::lerp(from.value[j], to.value[j], fraction);
        auto row = adapter.trial(previous.time, next.time, previous.value, next.value);
        if (!row.at("converged").template get<bool>()) {
          if (req.finite)
            check_finite(row);
          for (auto const *key : {"strain", "stress", "iterations", "return_map_iterations"})
            if (row.contains(key))
              attempt[key] = row.at(key);
          throw nm::cutback_error("step did not converge");
        }
        check_finite(row);
        point.accept();
        check_finite(history(point));
        row["requested_time"] = to.time;
        row["time"] = next.time;
        row["cutbacks"] = level;
        for (auto const &name : diagnostics)
          if (!req.outputs.contains(name))
            row.erase(name);
          else if (!row.contains(name))
            row[name] = nullptr;
        rows.push_back(std::move(row));
        previous = std::move(next);
      }
    } catch (...) {
      point.restore(saved);
      try {
        throw;
      } catch (nm::fatal_error const &e) {
        result["error"] = e.what();
      } catch (std::runtime_error const &e) {
        if (level < req.max_cutbacks)
          continue;
        result["error"] = e.what();
      } catch (std::exception const &e) {
        result["error"] = e.what();
      } catch (...) {
        result["error"] = "unknown material failure";
      }
      result["status"] = "failed";
      result["failed_time"] = to.time;
      result["failed_attempt"] = std::move(attempt);
      return false;
    }
    for (auto &row : rows)
      result["steps"].push_back(std::move(row));
    return true;
  }
}

template<class Adapter>
json run(json const &doc, request const &req, nm::material_context<policy> &ctx) {
  Adapter adapter{ctx, doc};
  auto &point = adapter.point();
  if (doc.contains("checkpoint"))
    history(point, &doc.at("checkpoint").at("history"), true);
  else if (doc.contains("initial_history"))
    history(point, &doc.at("initial_history"));
  check_finite(history(point));
  if constexpr (requires { adapter.validate_history(); })
    adapter.validate_history();
  json result{{"schema_version", 1}, {"status", "success"}, {"units", doc.at("units")}, {"steps", json::array()}};
  auto last = req.start;
  for (auto const &step : req.steps) {
    if (!advance(adapter, req, last, step, result))
      break;
    last = step;
  }
  result["checkpoint"] = {{"identity", req.identity}, {"time", last.time}, {"value", last.value},
                          {"history", history(point)}};
  return result;
}

inline int execute(std::filesystem::path const &path) {
  try {
    auto doc = report::detail::parse_file(path);
    if (doc.contains("plugins")) {
      doc["plugins"] = report::detail::absolute_plugins(doc.at("plugins"), path.parent_path(), "history");
      doc["plugins"] = report::load_plugins<policy>(doc);
    }
    request const req{doc};
    auto defaults = json::object();
    report::case_model<policy> model(doc, &defaults);
    // A console postprocessor would interleave tables with the JSON result.
    for (auto const *material : model.context().materials())
      if (dynamic_cast<nm::property_console_logger<policy> const *>(material))
        throw std::invalid_argument("property_console_logger writes to stdout; select history outputs instead");
    json result;
    if (req.finite)
      result = run<finite_history>(doc, req, model.context());
    else if (doc.at("control") == "scalar_strain")
      result = run<scalar_history>(doc, req, model.context());
    else
      result = run<native_history>(doc, req, model.context());
    result["defaulted_parameters"] = std::move(defaults);
    std::cout << result.dump() << '\n';
    return result.at("status") == "success" ? 0 : 1;
  } catch (std::exception const &e) {
    std::cout << json{{"schema_version", 1}, {"status", "invalid"}, {"error", e.what()}}.dump() << '\n';
    return 2;
  } catch (...) {
    std::cout << json{{"schema_version", 1}, {"status", "invalid"}, {"error", "unknown setup failure"}}.dump() << '\n';
    return 2;
  }
}
} // namespace history_report
