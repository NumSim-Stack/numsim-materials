#ifndef NUMSIM_MATERIALS_REPORTS_HISTORY_NATIVE_H
#define NUMSIM_MATERIALS_REPORTS_HISTORY_NATIVE_H

#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "numsim-materials/driver/material_point_driver.h"
#include "numsim-materials/materials/j2_plasticity.h"
#include "numsim-materials/materials/linear_elasticity.h"
#include "numsim-materials/report/report_json.h"

namespace history_report {

/// A small-strain trial under prescribed strain and/or stress. The caller owns material-point transactions.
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
  using j2_material = numsim::materials::j2_plasticity<policy>;

public:
  native_history(context &ctx, json const &doc)
      : native_history(ctx, doc, read_material(ctx, doc.at("point"))) {}

  [[nodiscard]] numsim::materials::material_point<policy> &point() noexcept { return m_driver.point(); }

  json trial(double old_time, double time, std::vector<double> const &, std::vector<double> const &value) {
    double const dt = time - old_time;
    if (!std::isfinite(dt) || dt <= 0)
      throw std::invalid_argument("native history requires a finite, positive time increment");
    values strain{}, stress{};
    for (std::size_t a = 0; a < components; ++a)
      (m_control.stress_components[a] ? stress : strain)[a] = value[a];
    auto const result = m_driver.step(numsim::materials::symmetric_tensor<double>(strain),
                                      numsim::materials::symmetric_tensor<double>(stress),
                                      m_control.projector, old_time, dt);
    json row{{"strain", read_components(result.strain)},
             {"stress", read_components(result.stress)},
             {"iterations", result.residuals.size() - 1},
             {"tangent", read_tangent(result.tangent)},
             {"converged", result.converged}};
    if (m_j2)
      m_j2->record(row, result.stress);
    return row;
  }

private:
  struct load_scheme {
    driver::control projector;
    std::array<bool, components> stress_components{};

    explicit load_scheme(std::span<std::string_view const> names)
        : projector(driver::control::mixed(names)) {
      for (auto const name : names)
        stress_components[numsim::materials::component_index(name)] = true;
    }
  };

  struct j2_diagnostics {
    j2_material const &material;
    numsim::materials::history_property<double> const &kappa;
    numsim::materials::history_property<tensor2> const &plastic_strain;
    double const &hardening;
    double const &sigma_0;

    void record(json &row, tensor2 const &stress) const {
      tensor2 const deviator{tmech::dev(stress)};
      row["yield"] = std::sqrt(1.5 * tmech::dcontract(deviator, deviator)) - sigma_0 - hardening;
      row["state"] = {{"equivalent_plastic_strain", kappa.new_value()},
                      {"plastic_strain", read_components(plastic_strain.new_value())},
                      {"hardening_stress", hardening}};
      row["return_map_iterations"] = material.return_map_iterations();
    }
  };

  native_history(context &ctx, json const &doc, j2_material const *j2)
      : m_control(read_control(doc)), m_driver(ctx, numsim::materials::report::parse_point<policy>(doc)) {
    if (j2)
      m_j2.emplace(*j2, point().history<double>(j2->name(), "equivalent_plastic_strain"),
                   point().history<tensor2>(j2->name(), "plastic_strain"),
                   point().output<double>(j2->get_parameter<std::string>("hardening_source"), "hardening_stress"),
                   j2->get_parameter<double>("sigma_0"));
  }

  static load_scheme read_control(json const &doc) {
    auto const &control = doc.at("control");
    if (control == "strain")
      return load_scheme{{}};
    if (control == "stress")
      return load_scheme{numsim::materials::symmetric_components};
    using namespace numsim::materials::report::detail;
    auto const names = get<std::vector<std::string>>(doc, "stress_components");
    std::vector<std::string_view> const views(names.begin(), names.end());
    return in_context("\"stress_components\"", [&] { return load_scheme{views}; });
  }

  static j2_material const *read_material(context &ctx, json const &point) {
    auto const source = point.at("stress_source").get<std::string>();
    auto const *material = ctx.find(source);
    auto const *j2 = dynamic_cast<j2_material const *>(material);
    auto const *elastic = dynamic_cast<numsim::materials::linear_elasticity<policy> const *>(material);
    if (!j2 && !elastic)
      throw std::invalid_argument("native history point.stress_source must name a j2_plasticity or linear_elasticity material");
    auto const *strain_key = j2 ? "strain_source" : "strain_producer_name";
    if (point.at("strain_source").get<std::string>() != material->get_parameter<std::string>(strain_key) ||
        material->get_parameter<std::string>("strain_property") != "strain")
      throw std::invalid_argument("native history point.strain_source must drive the material's strain");
    auto const tangent_source = point.value("tangent_source", std::string{});
    if ((!tangent_source.empty() && tangent_source != source) || point.value("stress_property", "stress") != "stress" ||
        point.value("tangent_property", "tangent") != "tangent")
      throw std::invalid_argument("native history point must use the material's stress and tangent outputs");
    return j2;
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

  load_scheme m_control;
  driver m_driver;
  std::optional<j2_diagnostics> m_j2;
};

} // namespace history_report

#endif // NUMSIM_MATERIALS_REPORTS_HISTORY_NATIVE_H
