#ifndef NUMSIM_MATERIALS_REPORT_HISTORY_SCALAR_H
#define NUMSIM_MATERIALS_REPORT_HISTORY_SCALAR_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "numsim-materials/core/errors.h"
#include "numsim-materials/driver/external_state_source.h"
#include "numsim-materials/driver/material_point.h"
#include "numsim-materials/report/report_json.h"

namespace history_report {

/// Prescribed scalar strain and time. The caller owns material-point transactions.
class scalar_history {
  using policy = numsim::materials::material_policy_default;
  using source = numsim::materials::external_scalar_source<policy>;
  using point_type = numsim::materials::material_point<policy>;
  using context_type = numsim::materials::material_context<policy>;
  using json = nlohmann::json;

  struct settings {
    std::string strain_source, time_source, stress_source;
    json state;
    bool tangent;
    std::string iterations, yield, dissipation;
  };

public:
  scalar_history(context_type &context, json const &doc) : scalar_history{context, parse(doc)} {}

  [[nodiscard]] point_type &point() noexcept { return m_point; }

  json trial(double old_time, double time, std::vector<double> const &old_value, std::vector<double> const &value) {
    auto const dt = time - old_time;
    if (!std::isfinite(dt) || dt <= 0.0)
      throw std::invalid_argument("scalar history: time increment must be finite and positive");

    m_strain.bind(old_value.at(0), value.at(0));
    m_time.bind(old_time, time);
    m_point.evaluate();

    auto state = json::object();
    for (auto const &entry : m_state)
      state[entry.name] = finite(entry.value->new_value(), entry.name);
    json tangent = nullptr, iterations = nullptr;
    if (m_tangent)
      tangent = json::array({json::array({finite(*m_tangent, "tangent")})});
    if (m_iterations) {
      auto const count = finite(*m_iterations, "iterations");
      if (count < 0 || count > std::numeric_limits<int>::max() || std::trunc(count) != count)
        throw numsim::materials::cutback_error("scalar history: iteration count is not a nonnegative integer");
      iterations = static_cast<int>(count);
    }
    return {{"yield", m_yield ? json(*m_yield) : json(nullptr)},
            {"dissipation", m_dissipation ? json(*m_dissipation) : json(nullptr)},
            {"strain", value}, {"stress", {finite(m_stress, "stress")}}, {"state", state},
            {"iterations", iterations}, {"tangent", tangent}, {"converged", true}};
  }

private:
  scalar_history(context_type &context, settings const &config)
      : m_point{context, point_parameters(config)},
        m_strain{m_point.input<source>(config.strain_source)},
        m_time{m_point.input<source>(config.time_source)},
        m_stress{m_point.output<double>(config.stress_source)} {
    for (auto const &input : {config.strain_source, config.time_source})
      if (!m_point.has_path(config.stress_source, input))
        throw std::invalid_argument("scalar history: source '" + input + "' must drive '" + config.stress_source + "'");
    for (auto const &[name, value] : config.state.items()) {
      if (name.empty() || !value.is_string())
        throw std::invalid_argument("scalar history: point.state must map names to 'material::property' references");
      auto const path = numsim::materials::connection_source::parse(value.get<std::string>());
      m_state.push_back({name, &m_point.history<double>(path.material, path.property)});
    }
    if (!config.iterations.empty())
      m_iterations = &m_point.output<double>(config.iterations);
    if (!config.yield.empty())
      m_yield = &m_point.output<double>(config.yield);
    if (!config.dissipation.empty())
      m_dissipation = &m_point.output<double>(config.dissipation);
    if (config.tangent)
      m_tangent = &m_point.derivative<double>(config.stress_source, config.strain_source);
  }

  static settings parse(json const &doc) {
    namespace detail = numsim::materials::report::detail;
    return detail::in_context("report: \"point\"", [&] {
      auto const &point = doc.at("point");
      if (!point.is_object())
        throw std::invalid_argument("expected an object");
      detail::require_known_keys(point, {"strain_source", "time_source", "stress_source", "stress_property",
                                         "state", "tangent", "iterations", "yield", "dissipation"});
      auto const strain = detail::get<std::string>(point, "strain_source");
      auto const time = detail::get<std::string>(point, "time_source");
      auto const stress = detail::get<std::string>(point, "stress_source");
      auto const stress_property = detail::get<std::string>(point, "stress_property", "stress");
      for (auto const &name : {strain, time, stress, stress_property})
        if (name.empty() || name.contains("::"))
          throw std::invalid_argument("strain_source, time_source, stress_source and stress_property must be plain names");
      if (strain == time)
        throw std::invalid_argument("strain_source and time_source must be distinct");
      auto const state = detail::get(point, "state", json::object());
      if (!state.is_object())
        throw std::invalid_argument("state must map names to 'material::property' references");
      return settings{strain, time, stress + "::" + stress_property, state,
                      detail::get(point, "tangent", true) &&
                          (!doc.contains("outputs") || std::ranges::contains(doc.at("outputs"), "tangent")),
                      detail::get<std::string>(point, "iterations", ""), detail::get<std::string>(point, "yield", ""),
                      detail::get<std::string>(point, "dissipation", "")};
    });
  }

  static policy::ParameterHandler point_parameters(settings const &config) {
    policy::ParameterHandler parameters;
    parameters.insert<std::vector<std::string>>("inputs", {config.strain_source, config.time_source});
    return parameters;
  }

  static double finite(double value, std::string const &name) {
    if (!std::isfinite(value))
      throw numsim::materials::cutback_error("scalar history: non-finite " + name);
    return value;
  }

  struct state_output {
    std::string name;
    numsim::materials::history_property<double> const *value;
  };

  point_type m_point;
  source &m_strain;
  source &m_time;
  double const &m_stress;
  std::vector<state_output> m_state;
  double const *m_tangent{nullptr};
  double const *m_iterations{nullptr}, *m_yield{nullptr}, *m_dissipation{nullptr};
};

} // namespace history_report

#endif
