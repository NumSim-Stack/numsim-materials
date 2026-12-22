#ifndef NUMSIM_MATERIALS_REPORTS_HISTORY_NATIVE_H
#define NUMSIM_MATERIALS_REPORTS_HISTORY_NATIVE_H

#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "numsim-materials/driver/material_point_driver.h"
#include "numsim-materials/materials/j2_plasticity.h"
#include "numsim-materials/report/report_json.h"

namespace history_report {

/// A small-strain J2 trial under prescribed strain or stress. The caller owns material-point transactions.
class native_history {
  using policy = numsim::materials::material_policy_default;
  using context = numsim::materials::material_context<policy>;
  using driver = numsim::materials::material_point_driver<policy>;
  using tensor2 = driver::tensor2;
  using tensor4 = driver::tensor4;
  using json = nlohmann::json;
  static constexpr auto components = numsim::materials::symmetric_components.size();
  using values = std::array<double, components>;
  using matrix = std::array<values, components>;

public:
  native_history(context &ctx, json const &doc)
      : m_stress_control(read_control(doc)), m_j2(read_material(ctx, doc.at("point"))),
        m_driver(ctx, numsim::materials::report::parse_point<policy>(doc)),
        m_kappa(point().history<double>(m_j2.name(), "equivalent_plastic_strain")),
        m_plastic_strain(point().history<tensor2>(m_j2.name(), "plastic_strain")),
        m_hardening(point().output<double>(m_j2.get_parameter<std::string>("hardening_source"), "hardening_stress")),
        m_sigma_0(m_j2.get_parameter<double>("sigma_0")) {}

  [[nodiscard]] numsim::materials::material_point<policy> &point() noexcept { return m_driver.point(); }

  json trial(double old_time, double time, std::vector<double> const &, std::vector<double> const &value) {
    double const dt = time - old_time;
    if (!std::isfinite(dt) || dt <= 0)
      throw std::invalid_argument("native history requires a finite, positive time increment");
    // The driver's accepted input supplies its old strain, including under stress control.
    auto const load = numsim::materials::symmetric_tensor<double>(std::span<double const, components>{value});
    auto const control = m_stress_control ? driver::control::mixed(numsim::materials::symmetric_components)
                                          : driver::control::strain();
    auto const result = m_driver.step(m_stress_control ? tensor2{} : load, m_stress_control ? load : tensor2{},
                                      control, old_time, dt);
    tensor2 const deviator{tmech::dev(result.stress)};
    double const yield = std::sqrt(1.5 * tmech::dcontract(deviator, deviator)) - m_sigma_0 - m_hardening;
    auto const kappa = m_kappa.new_value();
    // The local solver leaves its last published count through elastic trials.
    auto const return_iterations = m_j2.return_map_iterations();
    return {{"strain", read_components(result.strain)},
            {"stress", read_components(result.stress)},
            {"state", {{"equivalent_plastic_strain", kappa},
                       {"plastic_strain", read_components(m_plastic_strain.new_value())},
                       {"hardening_stress", m_hardening}}},
            {"iterations", result.residuals.size() - 1},
            {"return_map_iterations", return_iterations},
            {"tangent", read_tangent(result.tangent)},
            {"converged", result.converged},
            {"yield", yield}};
  }

private:
  static bool read_control(json const &doc) {
    auto const control = doc.at("control").get<std::string>();
    if (control != "strain" && control != "stress")
      throw std::invalid_argument("native history control must be 'strain' or 'stress'");
    return control == "stress";
  }

  static numsim::materials::j2_plasticity<policy> const &read_material(context &ctx, json const &point) {
    auto const source = point.at("stress_source").get<std::string>();
    auto const *material = dynamic_cast<numsim::materials::j2_plasticity<policy> const *>(ctx.find(source));
    if (!material)
      throw std::invalid_argument("native history point.stress_source must name a j2_plasticity material");
    if (point.at("strain_source").get<std::string>() != material->get_parameter<std::string>("strain_source") ||
        material->get_parameter<std::string>("strain_property") != "strain")
      throw std::invalid_argument("native history point.strain_source must drive the J2 material's strain");
    auto const tangent_source = point.value("tangent_source", std::string{});
    if ((!tangent_source.empty() && tangent_source != source) || point.value("stress_property", "stress") != "stress" ||
        point.value("tangent_property", "tangent") != "tangent")
      throw std::invalid_argument("native history point must use the J2 material's stress and tangent outputs");
    return *material;
  }

  static values read_components(tensor2 const &tensor) {
    values result{};
    for (std::size_t a = 0; a < components; ++a) {
      auto const [i, j] = numsim::materials::symmetric_indices[a];
      result[a] = tensor(i, j);
    }
    return result;
  }

  // A shear column differentiates with respect to the shared value of eps_kl and eps_lk.
  static matrix read_tangent(tensor4 const &tensor) {
    matrix result{};
    for (std::size_t a = 0; a < components; ++a) {
      auto const [i, j] = numsim::materials::symmetric_indices[a];
      for (std::size_t b = 0; b < components; ++b) {
        auto const [k, l] = numsim::materials::symmetric_indices[b];
        result[a][b] = tensor(i, j, k, l);
        if (k != l)
          result[a][b] += tensor(i, j, l, k);
      }
    }
    return result;
  }

  bool m_stress_control;
  numsim::materials::j2_plasticity<policy> const &m_j2;
  driver m_driver;
  numsim::materials::history_property<double> const &m_kappa;
  numsim::materials::history_property<tensor2> const &m_plastic_strain;
  double const &m_hardening;
  double const &m_sigma_0;
};

} // namespace history_report

#endif // NUMSIM_MATERIALS_REPORTS_HISTORY_NATIVE_H
