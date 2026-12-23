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
#include "numsim-materials/materials/exponential_damage_law.h"
#include "numsim-materials/materials/isotropic_damage.h"
#include "numsim-materials/materials/j2_plasticity.h"
#include "numsim-materials/materials/linear_elasticity.h"
#include "numsim-materials/materials/strain_threshold_yield.h"
#include "numsim-materials/materials/von_mises_state_function.h"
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
  using elastic_material = numsim::materials::linear_elasticity<policy>;
  using damaged_material = numsim::materials::isotropic_damage<policy>;
  using damage_law = numsim::materials::exponential_damage_law<policy>;

public:
  native_history(context &ctx, json const &doc)
      : native_history(ctx, doc, read_material(ctx, doc.at("point"))) {}

  [[nodiscard]] numsim::materials::material_point<policy> &point() noexcept { return m_driver.point(); }

  void validate_history() const {
    if (m_damage && !(m_damage->kappa.old_value() >= m_damage->kappa_0))
      throw std::invalid_argument("isotropic damage history requires kappa >= kappa_0");
  }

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
             {"tangent", read_tangent(m_damage ? m_damage->tangent : result.tangent)},
             {"converged", result.converged}};
    if (m_j2)
      m_j2->record(row, result.stress);
    if (m_damage && result.converged)
      m_damage->record(row, result.strain);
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

  struct damage_diagnostics {
    damage_law const &law;
    numsim::materials::history_property<double> const &kappa;
    double const &equivalent_strain;
    double const &damage;
    tensor2 const &elastic_stress;
    tensor4 const &tangent;
    double kappa_0;

    void record(json &row, tensor2 const &strain) const {
      double const increment = damage - law.response(kappa.old_value()).first;
      double const Y = 0.5 * tmech::dcontract(strain, elastic_stress);
      row["state"] = {{"damage", damage}, {"kappa", kappa.new_value()}, {"equivalent_strain", equivalent_strain}};
      row["energy"] = (1 - damage) * Y;
      row["dissipation"] = Y * increment;
      row["active"] = increment > 0;
    }
  };

  native_history(context &ctx, json const &doc, context::material_interface_type const &material)
      : m_control(read_control(doc)), m_driver(ctx, numsim::materials::report::parse_point<policy>(doc)) {
    if (auto const *j2 = dynamic_cast<j2_material const *>(&material))
      m_j2.emplace(*j2, point().history<double>(j2->name(), "equivalent_plastic_strain"),
                   point().history<tensor2>(j2->name(), "plastic_strain"),
                   point().output<double>(j2->get_parameter<std::string>("hardening_source"), "hardening_stress"),
                   j2->get_parameter<double>("sigma_0"));
    if (auto const *damaged = dynamic_cast<damaged_material const *>(&material))
      m_damage.emplace(read_damage(ctx, doc.at("point").at("strain_source").get<std::string>(), *damaged));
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

  static context::material_interface_type const &read_material(context &ctx, json const &point) {
    auto const source = point.at("stress_source").get<std::string>();
    auto const *material = ctx.find(source);
    auto const *j2 = dynamic_cast<j2_material const *>(material);
    auto const *elastic = dynamic_cast<elastic_material const *>(material);
    auto const *damaged = dynamic_cast<damaged_material const *>(material);
    if (!j2 && !elastic && !damaged)
      throw std::invalid_argument("native history point.stress_source must name j2_plasticity, linear_elasticity or isotropic_damage");
    auto const *strain_key = j2 ? "strain_source" : "strain_producer_name";
    if (!damaged && (point.at("strain_source").get<std::string>() != material->get_parameter<std::string>(strain_key) ||
                     material->get_parameter<std::string>("strain_property") != "strain"))
      throw std::invalid_argument("native history point.strain_source must drive the material's strain");
    auto const tangent_source = point.value("tangent_source", std::string{});
    if ((!tangent_source.empty() && tangent_source != source) ||
        point.value("stress_property", "stress") != (damaged ? "damaged_stress" : "stress") ||
        point.value("tangent_property", "tangent") != (damaged ? "damaged_tangent" : "tangent"))
      throw std::invalid_argument("native history point must use the material's stress and tangent outputs");
    return *material;
  }

  damage_diagnostics read_damage(context &ctx, std::string const &strain_source, damaged_material const &damaged) {
    using namespace numsim::materials;
    auto const &elastic_source = damaged.get_parameter<std::string>("elastic_source");
    auto const &law_source = damaged.get_parameter<std::string>("damage_source");
    auto const &state_source = damaged.get_parameter<std::string>("state_source");
    auto const &yield_source = damaged.get_parameter<std::string>("yield_source");
    auto const *elastic = dynamic_cast<elastic_material const *>(ctx.find(elastic_source));
    auto const *law = dynamic_cast<damage_law const *>(ctx.find(law_source));
    auto const *state = dynamic_cast<von_mises_state_function<policy> const *>(ctx.find(state_source));
    auto const *yield = dynamic_cast<strain_threshold_yield<policy> const *>(ctx.find(yield_source));
    if (!elastic || !law || !state || !yield)
      throw std::invalid_argument("native isotropic damage requires linear elasticity, an exponential damage law, "
                                  "a von Mises state function and a strain threshold yield function");
    if (elastic->get_parameter<std::string>("strain_producer_name") != strain_source ||
        elastic->get_parameter<std::string>("strain_property") != "strain" ||
        state->get_parameter<std::string>("strain_source") != strain_source ||
        state->get_parameter<std::string>("strain_property") != "strain" ||
        yield->get_parameter<std::string>("state_source") != state_source ||
        law->get_parameter<std::string>("yield_source") != yield_source ||
        damaged.tangent_source() != elastic_source)
      throw std::invalid_argument("native isotropic damage requires a common strain, state, yield and elastic tangent chain");
    double const kappa_0 = law->get_parameter<double>("kappa_0");
    if (yield->get_parameter<double>("kappa_critical") != kappa_0)
      throw std::invalid_argument("native isotropic damage requires kappa_critical equal to kappa_0");
    if (!(elastic->get_parameter<double>("K") > 0 && elastic->get_parameter<double>("G") > 0))
      throw std::invalid_argument("native isotropic damage requires positive K and G");
    if (!(law->get_parameter<double>("d_max") < 1))
      throw std::invalid_argument("native isotropic damage requires d_max in (0, 1)");
    return {*law, point().history<double>(yield_source, "kappa"),
            point().output<double>(state_source, "equivalent_strain"),
            point().output<double>(law_source, "damage"), point().output<tensor2>(elastic_source, "stress"),
            ctx.derivative<tensor4>(damaged.name(), "damaged_stress", strain_source, "strain"), kappa_0};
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
  std::optional<damage_diagnostics> m_damage;
};

} // namespace history_report

#endif // NUMSIM_MATERIALS_REPORTS_HISTORY_NATIVE_H
