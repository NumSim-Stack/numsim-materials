#ifndef NUMSIM_MATERIALS_MEAN_FIELD_KERNELS_H
#define NUMSIM_MATERIALS_MEAN_FIELD_KERNELS_H

#include <cmath>
#include <ranges>
#include <map>
#include <memory>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <tmech/tmech.h>
#include "numsim-materials/core/elastic_constants.h"
#include "numsim-materials/core/isotropize.h"
#include "numsim-materials/core/object_spec.h"
#include "numsim-materials/core/parameter_helpers.h"
#include "numsim-materials/core/polarisation.h"
#include "numsim-materials/core/tensor_identities.h"
#include "numsim-materials/mean_field/kernel.h"
#include "numsim-materials/mean_field/shapes.h"
#include "numsim-materials/core/errors.h"

namespace numsim::materials::mean_field {

namespace detail {

/// The dilute concentration of a phase C_r in a reference medium: (I + S : C_ref^-1 : (C_r - C_ref))^-1.
template <typename T>
tmech::tensor<T, 3, 4> dilute(tmech::tensor<T, 3, 4> const &S, tmech::tensor<T, 3, 4> const &C_ref_inv, tmech::tensor<T, 3, 4> const &C_ref,
                              tmech::tensor<T, 3, 4> const &C) {
  return tmech::inv(sym_identity<T, 3>() + tmech::dcontract(S, tmech::tensor<T, 3, 4>{tmech::dcontract(C_ref_inv, tmech::tensor<T, 3, 4>{C - C_ref})}));
}

} // namespace detail

/// Equal strain: A_r = I.
template <typename Traits>
class voigt final : public kernel_base<voigt<Traits>, Traits> {
public:
  using base = kernel_base<voigt<Traits>, Traits>;
  using typename kernel<Traits>::value_type;
  using typename kernel<Traits>::tensor4;
  explicit voigt(typename base::parameter_handler p) : base(std::move(p)) {}
  [[nodiscard]] kernel_needs needs() const noexcept override { return {false, false}; }
  void concentrations(std::span<phase_view<value_type> const>, std::span<tensor4> A) override {
    for (auto &a : A)
      a = sym_identity<value_type, 3>();
  }
};

/// Equal stress weighted with equal strain: A_r = (1 - w) I + w C_r^-1 : C_R, C_R = (sum_r c_r C_r^-1)^-1;
/// Reuss w = 1, Hill w = 1/2.
template <typename Traits>
class reuss_hill_base {
protected:
  using value_type = typename Traits::value_type;
  using tensor4 = tmech::tensor<value_type, 3, 4>;
  static void compute(value_type w, std::span<phase_view<value_type> const> phases, std::span<tensor4> A) {
    std::vector<tensor4> C_inv(phases.size());
    tensor4 compliance;
    for (auto const& [phase, inverse] : std::views::zip(phases, C_inv)) {
      inverse = tmech::inv(*phase.tangent);
      compliance += phase.fraction * inverse;
    }
    tensor4 const C_R{tmech::inv(compliance)};
    for (auto const& [a, inverse] : std::views::zip(A, C_inv))
      a = (1 - w) * sym_identity<value_type, 3>() + w * tmech::dcontract(inverse, C_R);
  }
};

template <typename Traits>
class reuss final : public kernel_base<reuss<Traits>, Traits>, reuss_hill_base<Traits> {
public:
  using base = kernel_base<reuss<Traits>, Traits>;
  using typename kernel<Traits>::value_type;
  using typename kernel<Traits>::tensor4;
  explicit reuss(typename base::parameter_handler p) : base(std::move(p)) {}
  [[nodiscard]] kernel_needs needs() const noexcept override { return {true, false}; }
  void concentrations(std::span<phase_view<value_type> const> phases, std::span<tensor4> A) override {
    reuss_hill_base<Traits>::compute(value_type{1}, phases, A);
  }
};

template <typename Traits>
class hill final : public kernel_base<hill<Traits>, Traits>, reuss_hill_base<Traits> {
public:
  using base = kernel_base<hill<Traits>, Traits>;
  using typename kernel<Traits>::value_type;
  using typename kernel<Traits>::tensor4;
  explicit hill(typename base::parameter_handler p) : base(std::move(p)) {}
  [[nodiscard]] kernel_needs needs() const noexcept override { return {true, false}; }
  void concentrations(std::span<phase_view<value_type> const> phases, std::span<tensor4> A) override {
    reuss_hill_base<Traits>::compute(value_type{0.5}, phases, A);
  }
};

/// Every inclusion alone in the matrix (the first phase): A_r = T_r from the phase's Eshelby tensor and
/// A_m = (I - sum_r c_r T_r) / c_m, so that the phase strains average to the composite strain.
template <typename Traits>
class dilute final : public kernel_base<dilute<Traits>, Traits> {
public:
  using base = kernel_base<dilute<Traits>, Traits>;
  using typename kernel<Traits>::value_type;
  using typename kernel<Traits>::tensor4;
  explicit dilute(typename base::parameter_handler p) : base(std::move(p)) {}
  [[nodiscard]] kernel_needs needs() const noexcept override { return {true, true}; }
  void concentrations(std::span<phase_view<value_type> const> phases, std::span<tensor4> A) override {
    auto const &Cm{*phases[0].tangent};
    tensor4 const Cm_inv{tmech::inv(Cm)};
    tensor4 rest{sym_identity<value_type, 3>()};
    for (std::size_t r{1}; r < phases.size(); ++r) {
      A[r] = detail::dilute(*phases[r].eshelby, Cm_inv, Cm, *phases[r].tangent);
      rest -= phases[r].fraction * A[r];
    }
    A[0] = rest / phases[0].fraction;
  }
};

/// The inclusions in the matrix strain: A_m = (c_m I + sum_r c_r T_r)^-1, A_r = T_r : A_m.
template <typename Traits>
class mori_tanaka final : public kernel_base<mori_tanaka<Traits>, Traits> {
public:
  using base = kernel_base<mori_tanaka<Traits>, Traits>;
  using typename kernel<Traits>::value_type;
  using typename kernel<Traits>::tensor4;
  explicit mori_tanaka(typename base::parameter_handler p) : base(std::move(p)) {}
  [[nodiscard]] kernel_needs needs() const noexcept override { return {true, true}; }
  void concentrations(std::span<phase_view<value_type> const> phases, std::span<tensor4> A) override {
    auto const &Cm{*phases[0].tangent};
    tensor4 const Cm_inv{tmech::inv(Cm)};
    tensor4 sum{phases[0].fraction * sym_identity<value_type, 3>()};
    for (std::size_t r{1}; r < phases.size(); ++r) {
      A[r] = detail::dilute(*phases[r].eshelby, Cm_inv, Cm, *phases[r].tangent);
      sum += phases[r].fraction * A[r];
    }
    A[0] = tmech::inv(sum);
    for (std::size_t r{1}; r < phases.size(); ++r)
      A[r] = tmech::dcontract(tensor4{A[r]}, A[0]);
  }
};

/// Every phase embedded in the effective medium C: A_r = T_r : (sum_s c_s T_s)^-1, C = sum_r c_r C_r : A_r,
/// iterated to "tolerance" with relaxed steps from the last converged C (Voigt at first).
/// "reference": "anisotropic" (default): T_r = (I + P_r(C) : (C_r - C))^-1 with Hill's polarisation tensor of
/// the shape in C itself; "isotropised": T_r = (I + S_r(nu0) : C0^-1 : (C_r - C0))^-1 in C0 = iso(C).
///
/// Parameters: "shapes" {phase: {"type": sphere | cylinder | spheroid | ellipsoid, ...}} for every phase,
/// "reference", "quadrature": "auto" (default: Legendre for non-spheres, Lebedev 77 for spheres), "legendre"
/// ("quadrature_order" 12 points per panel, at most 64) or "lebedev" ("lebedev_degree" 41, a tabled degree);
/// "azimuth_mapping": "none", "balanced" (default), or "flat_weight" for Legendre and cylinder line rules,
/// "relaxation" (0.5, in (0, 1]), "tolerance" (1e-10),
/// "max_iterations" (100).
template <typename Traits>
class self_consistent final : public kernel_base<self_consistent<Traits>, Traits> {
public:
  using base = kernel_base<self_consistent<Traits>, Traits>;
  using typename kernel<Traits>::value_type;
  using typename kernel<Traits>::tensor4;
  using spec = object_spec<typename base::parameter_handler>;
  enum class reference_medium { anisotropic, isotropised };

  explicit self_consistent(typename base::parameter_handler p)
      : base(std::move(p)), m_reference(parse_reference(base::template get<std::string>("reference"))),
        m_relaxation(base::template get<value_type>("relaxation")), m_tolerance(base::template get<value_type>("tolerance")),
        m_max_iterations(base::template get<int>("max_iterations")), m_order(base::template get<int>("quadrature_order")),
        m_degree(base::template get<int>("lebedev_degree")), m_quadrature(parse_quadrature(base::template get<std::string>("quadrature"))),
        m_mapping(parse_azimuth_mapping(base::template get<std::string>("azimuth_mapping"))) {
    if (!(m_relaxation > 0 && m_relaxation <= 1))
      throw std::invalid_argument("self_consistent: relaxation must lie in (0, 1]");
    if (!(m_tolerance > 0))
      throw std::invalid_argument("self_consistent: tolerance must be positive");
    if (m_max_iterations < 1)
      throw std::invalid_argument("self_consistent: max_iterations must be at least one");
    if (m_quadrature != polarisation::quadrature::lebedev && (m_order < 2 || m_order > max_order))
      throw std::invalid_argument(std::format("self_consistent: quadrature_order must lie in [2, {}], got {}", max_order, m_order));
    if (m_quadrature == polarisation::quadrature::lebedev) {
      try {
        (void)lebedev::rule(static_cast<std::size_t>(m_degree));
      } catch (std::invalid_argument const &e) {
        throw std::invalid_argument(std::string{"self_consistent: lebedev_degree: "} + e.what());
      }
    }
  }

  static typename base::input_parameter_controller parameters() {
    typename base::input_parameter_controller para;
    required<std::map<std::string, spec>>(para, "shapes");
    optional<std::string>(para, "reference", std::string{"anisotropic"});
    optional<std::string>(para, "quadrature", std::string{"auto"});
    optional<std::string>(para, "azimuth_mapping", std::string{"balanced"});
    optional<int>(para, "quadrature_order", 12);
    optional<int>(para, "lebedev_degree", 41);
    optional<value_type>(para, "relaxation", value_type{0.5});
    optional<value_type>(para, "tolerance", value_type{1e-10});
    optional<int>(para, "max_iterations", 100);
    return para;
  }

  [[nodiscard]] kernel_needs needs() const noexcept override { return {true, false}; }

  void bind(std::vector<std::string> const &names) override {
    auto const &shapes{base::template get<std::map<std::string, spec>>("shapes")};
    m_shapes.clear();
    m_rules.clear();
    for (auto const &n : names) {
      auto const it{shapes.find(n)};
      if (it == shapes.end())
        throw std::invalid_argument("self_consistent: no shape for phase '" + n + "'");
      m_shapes.push_back(shape_registry<Traits>().make(it->second));
      if (m_reference == reference_medium::anisotropic)
        m_rules.push_back(m_shapes.back()->polarisation_rule(
            {m_quadrature, static_cast<std::size_t>(m_quadrature == polarisation::quadrature::lebedev ? m_degree : m_order), m_mapping}));
    }
  }

  void concentrations(std::span<phase_view<value_type> const> phases, std::span<tensor4> A) override {
    if (m_shapes.size() != phases.size())
      throw std::logic_error("self_consistent: bind() the phase names first");
    tensor4 C{m_C.value_or(tensor4{})};
    if (!m_C)
      for (auto const &p : phases)
        C += p.fraction * *p.tangent;
    std::vector<tensor4> T(phases.size());
    value_type residual{0};
    for (int it{0}; it < m_max_iterations; ++it) {
      dilute_in(C, phases, T);
      tensor4 T_sum;
      for (auto const& [t, phase] : std::views::zip(T, phases))
        T_sum += phase.fraction * t;
      tensor4 const T_inv{tmech::inv(T_sum)};
      tensor4 C_new;
      for (auto const& [a, t, phase] : std::views::zip(A, T, phases)) {
        a = tmech::dcontract(t, T_inv);
        C_new += phase.fraction * tmech::dcontract(*phase.tangent, a);
      }
      residual = tmech::norm(tensor4{C_new - C}) / tmech::norm(C_new);
      if (!std::isfinite(residual))
        throw cutback_error(std::format("self_consistent: no convergence, non-finite residual in iteration {}", it + 1));
      if (residual <= m_tolerance) {
        m_C = C_new;
        return;
      }
      C = (1 - m_relaxation) * C + m_relaxation * C_new;
    }
    throw cutback_error(std::format("self_consistent: no convergence in {} iterations (residual {:g}, tolerance {:g})",
                                         m_max_iterations, residual, m_tolerance));
  }

private:
  /// The dilute concentrations T_r of the phases in the reference medium of C.
  void dilute_in(tensor4 const &C, std::span<phase_view<value_type> const> phases, std::span<tensor4> T) const {
    if (m_reference == reference_medium::anisotropic) {
      for (auto const& [t, rule, phase] : std::views::zip(T, m_rules, phases))
        t = tmech::inv(sym_identity<value_type, 3>() +
                       tmech::dcontract(polarisation::hill<value_type>(rule, C), tensor4{*phase.tangent - C}));
      return;
    }
    auto const [K, G]{isotropize(C)};
    tensor4 const C0{isotropic_stiffness<value_type, 3>(K, G)}, C0_inv{tmech::inv(C0)};
    for (auto const& [t, shape, phase] : std::views::zip(T, m_shapes, phases))
      t = detail::dilute(shape->eshelby(poisson_ratio(K, G)), C0_inv, C0, *phase.tangent);
  }

  static reference_medium parse_reference(std::string const &s) {
    if (s == "anisotropic")
      return reference_medium::anisotropic;
    if (s == "isotropised")
      return reference_medium::isotropised;
    throw std::invalid_argument("self_consistent: unknown reference '" + s + "' (anisotropic, isotropised)");
  }

  static polarisation::quadrature parse_quadrature(std::string const &s) {
    if (s == "auto")
      return polarisation::quadrature::automatic;
    if (s == "legendre")
      return polarisation::quadrature::legendre;
    if (s == "lebedev")
      return polarisation::quadrature::lebedev;
    throw std::invalid_argument("self_consistent: unknown quadrature '" + s + "' (auto, legendre, lebedev)");
  }

  static polarisation::azimuth_mapping parse_azimuth_mapping(std::string const &s) {
    if (s == "none")
      return polarisation::azimuth_mapping::none;
    if (s == "balanced")
      return polarisation::azimuth_mapping::balanced;
    if (s == "flat_weight")
      return polarisation::azimuth_mapping::flat_weight;
    throw std::invalid_argument("self_consistent: unknown azimuth_mapping '" + s + "' (none, balanced, flat_weight)");
  }

  static constexpr int max_order{64}; ///< ~1.8e5 directions per phase at aspect ratio 1000

  reference_medium m_reference;
  value_type m_relaxation, m_tolerance;
  int m_max_iterations, m_order, m_degree;
  polarisation::quadrature m_quadrature;
  polarisation::azimuth_mapping m_mapping;
  std::vector<std::unique_ptr<shape<Traits>>> m_shapes;
  std::vector<typename shape<Traits>::rule> m_rules; ///< polarisation rules of the anisotropic reference
  std::optional<tensor4> m_C; ///< the last converged medium: a warm start, not history
};

} // namespace numsim::materials::mean_field

#endif // NUMSIM_MATERIALS_MEAN_FIELD_KERNELS_H
