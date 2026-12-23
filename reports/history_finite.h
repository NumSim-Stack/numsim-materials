#ifndef NUMSIM_MATERIALS_REPORTS_HISTORY_FINITE_H
#define NUMSIM_MATERIALS_REPORTS_HISTORY_FINITE_H

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "numsim-materials/driver/deformation_gradient_driver.h"
#include "numsim-materials/report/report_json.h"

namespace history_report {

/// A finite-strain trial under prescribed deformation gradient and/or first Piola stress.
class finite_history {
  using policy = numsim::materials::material_policy_default;
  using context = numsim::materials::material_context<policy>;
  using driver = numsim::materials::deformation_gradient_driver<policy>;
  using tensor2 = driver::tensor2;
  using tensor4 = driver::tensor4;
  using json = nlohmann::json;
  static constexpr auto components = numsim::materials::full_components.size();
  using values = std::array<double, components>;
  using matrix = std::array<values, components>;

public:
  static std::vector<std::string> stress_components(json const &doc) {
    if (doc.at("control") == "deformation")
      return {};
    return numsim::materials::report::detail::get<std::vector<std::string>>(doc, "stress_components");
  }

  finite_history(context &ctx, json const &doc)
      : m_driver(ctx, point_parameters(doc)) {
    auto const &point_spec = doc.at("point");
    auto const deformation_source = point_spec.at("deformation_gradient_source").get<std::string>();
    auto const stress_source = point_spec.at("stress_source").get<std::string>();
    if (!ctx.has_path(stress_source, "stress", deformation_source, "deformation_gradient"))
      throw std::invalid_argument("finite history point.deformation_gradient_source must drive the stress output");
    m_energy = numsim::materials::property_value<double>(ctx.find_property(stress_source, "strain_energy"));
    auto const names = stress_components(doc);
    std::vector<std::string_view> const views(names.begin(), names.end());
    m_control = numsim::materials::report::detail::in_context("\"stress_components\"",
                                                             [&] { return driver::control::mixed(views); });
    for (auto const &name : names)
      m_stress_components[numsim::materials::full_component_index(name)] = true;
  }

  [[nodiscard]] numsim::materials::material_point<policy> &point() noexcept { return m_driver.point(); }

  json trial(double old_time, double time, std::vector<double> const &, std::vector<double> const &value) {
    double const dt = time - old_time;
    if (!std::isfinite(dt) || dt <= 0)
      throw std::invalid_argument("finite history requires a finite, positive time increment");
    values F{}, P{};
    for (std::size_t a = 0; a < components; ++a)
      (m_stress_components[a] ? P : F)[a] = value[a];
    auto const result = m_driver.step(numsim::materials::general_tensor<double>(F),
                                      numsim::materials::general_tensor<double>(P), m_control, old_time, dt);
    json row{{"strain", read_components(result.F)},
             {"stress", read_components(result.stress)},
             {"iterations", result.residuals.size() - 1},
             {"tangent", read_tangent(result.tangent)},
             {"converged", result.converged}};
    if (result.converged) {
      row["second_piola"] = read_components(tensor2{tmech::inv(result.F) * result.stress});
      row["cauchy"] = read_components(tensor2{result.stress * tmech::trans(result.F) / tmech::det(result.F)});
      if (m_energy)
        row["energy"] = *m_energy;
    }
    return row;
  }

private:
  static policy::ParameterHandler point_parameters(json const &doc) {
    auto params = numsim::materials::report::parse_point<policy>(doc);
    auto const &point = doc.at("point");
    auto const tangent_source = point.value("tangent_source", std::string{});
    if ((!tangent_source.empty() && tangent_source != point.at("stress_source").get<std::string>()) ||
        point.value("stress_property", "stress") != "stress" || point.value("tangent_property", "tangent") != "tangent")
      throw std::invalid_argument("finite history requires the stress material's 'stress' and 'tangent' properties");
    return params;
  }

  static values read_components(tensor2 const &tensor) {
    values result{};
    for (std::size_t a = 0; a < components; ++a) {
      auto const [i, j] = numsim::materials::full_indices[a];
      result[a] = tensor(i, j);
    }
    return result;
  }

  static matrix read_tangent(tensor4 const &tensor) {
    matrix result{};
    for (std::size_t a = 0; a < components; ++a) {
      auto const [i, j] = numsim::materials::full_indices[a];
      for (std::size_t b = 0; b < components; ++b) {
        auto const [k, l] = numsim::materials::full_indices[b];
        result[a][b] = tensor(i, j, k, l);
      }
    }
    return result;
  }

  driver m_driver;
  double const *m_energy = nullptr;
  driver::control m_control = driver::control::deformation();
  std::array<bool, components> m_stress_components{};
};

} // namespace history_report

#endif // NUMSIM_MATERIALS_REPORTS_HISTORY_FINITE_H
