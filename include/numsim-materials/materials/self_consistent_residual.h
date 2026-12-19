#ifndef NUMSIM_MATERIALS_SELF_CONSISTENT_RESIDUAL_H
#define NUMSIM_MATERIALS_SELF_CONSISTENT_RESIDUAL_H

#include "numsim-materials/core/isotropize.h"
#include "numsim-materials/core/material_base.h"
#include "numsim-materials/core/tensor_space.h"
#include "numsim-materials/mean_field/shapes.h"
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace numsim::materials {

/// SCS equations for a rank-four, minor-symmetric unknown of a graph system.
/// C = sum(c_r C_r) + scale * correction; residual = (C - sum(c_r C_r:A_r))/scale.
/// All local partials are analytical; the graph assembles the Newton and implicit derivatives.
/// Shapes and quadrature rules are fixed parameters, not differentiation inputs.
template <typename Traits> class self_consistent_residual final : public material_base<self_consistent_residual<Traits>, Traits> {
public:
  using base = material_base<self_consistent_residual<Traits>, Traits>;
  using T = typename base::value_type;
  using tensor4 = tmech::tensor<T, 3, 4>;
  using tensor8 = tmech::tensor<T, 3, 8>;
  using spec = object_spec<typename base::parameter_handler>;
  static_assert(base::Dim == 3);

  template <typename... Args>
  explicit self_consistent_residual(Args &&...args)
      : base(std::forward<Args>(args)...), m_C(base::template add_output<tensor4>("tangent")),
        m_B(base::template add_output<tensor4>("reference_tangent")), m_N(base::template add_output<tensor4>("normalization_inverse")),
        m_R(base::template add_output<tensor4>("residual")), m_U(unknown_input()), m_scale(base::template get_parameter<T>("scale")) {
    if (!(m_scale > 0) || !std::isfinite(m_scale))
      throw std::invalid_argument("self_consistent_residual: scale must be finite and positive");
    auto const &ref = base::template get_parameter<std::string>("reference");
    if (ref != "anisotropic" && ref != "isotropised")
      throw std::invalid_argument("self_consistent_residual: unknown reference '" + ref + "'");
    m_isotropic = ref == "isotropised";
    auto const &q = base::template get_parameter<std::string>("quadrature");
    auto const &a = base::template get_parameter<std::string>("azimuth_mapping");
    if (q != "auto" && q != "legendre" && q != "lebedev")
      throw std::invalid_argument("self_consistent_residual: unknown quadrature '" + q + "'");
    if (a != "none" && a != "balanced" && a != "flat_weight")
      throw std::invalid_argument("self_consistent_residual: unknown azimuth_mapping '" + a + "'");
    int order = base::template get_parameter<int>(q == "lebedev" ? "lebedev_degree" : "quadrature_order");
    if (q != "lebedev" && (order < 2 || order > 64))
      throw std::invalid_argument("self_consistent_residual: quadrature_order must lie in [2, 64]");
    if (q == "lebedev")
      (void)lebedev::rule(static_cast<std::size_t>(order));
    polarisation::scheme scheme{q == "auto"       ? polarisation::quadrature::automatic
                                : q == "legendre" ? polarisation::quadrature::legendre
                                                  : polarisation::quadrature::lebedev,
                                static_cast<std::size_t>(order),
                                a == "none"       ? polarisation::azimuth_mapping::none
                                : a == "balanced" ? polarisation::azimuth_mapping::balanced
                                                  : polarisation::azimuth_mapping::flat_weight};
    auto const &names = base::template get_parameter<std::vector<std::string>>("phases");
    auto const &shapes = base::template get_parameter<std::map<std::string, spec>>("shapes");
    if (names.empty())
      throw std::invalid_argument("self_consistent_residual: needs at least one phase");
    for (auto const &name : names) {
      auto it = shapes.find(name);
      if (it == shapes.end())
        throw std::invalid_argument("self_consistent_residual: no shape for phase '" + name + "'");
      m_rules.push_back(mean_field::shape_registry<Traits>().make(it->second)->polarisation_rule(scheme));
      m_phase.push_back(&base::template add_input<tensor4>(name, "tangent", EdgeKind::Global));
      m_fraction.push_back(&base::template add_input<T>(name, "volume_fraction", EdgeKind::Global));
      m_P.push_back(&base::template add_output<tensor4>("polarisation_" + name));
      m_T.push_back(&base::template add_output<tensor4>("dilute_" + name));
      m_A.push_back(&base::template add_output<tensor4>("concentration_" + name));
    }
    base::add_callback(&self_consistent_residual::trial, m_C).reads(m_U, m_phase, m_fraction).partials(m_C, m_U, m_phase, m_fraction);
    base::add_callback(&self_consistent_residual::reference, m_B).reads(m_C).partials(m_B, m_C);
    auto p = base::add_callback(&self_consistent_residual::polarisation, m_P).reads(m_B);
    for (auto out : m_P)
      p.partials(*out, m_B);
    for (std::size_t r = 0; r < m_T.size(); ++r)
      base::add_callback([this, r] { dilute(r); }, *m_T[r]).reads(m_B, *m_P[r], *m_phase[r]).partials(*m_T[r], m_B, *m_P[r], *m_phase[r]);
    base::add_callback(&self_consistent_residual::normalize, m_N).reads(m_T, m_fraction).partials(m_N, m_T, m_fraction);
    for (std::size_t r = 0; r < m_A.size(); ++r)
      base::add_callback([this, r] { concentration(r); }, *m_A[r]).reads(*m_T[r], m_N).partials(*m_A[r], *m_T[r], m_N);
    base::add_callback(&self_consistent_residual::residual, m_R)
        .reads(m_C, m_phase, m_fraction, m_A)
        .partials(m_R, m_C, m_phase, m_fraction, m_A);
  }

  static typename base::input_parameter_controller parameters() {
    auto p = base::parameters();
    required<std::vector<std::string>>(p, "phases");
    required<std::map<std::string, spec>>(p, "shapes");
    required<std::string>(p, "unknown_source");
    optional<T>(p, "scale", T{1});
    optional<std::string>(p, "reference", std::string{"anisotropic"});
    optional<std::string>(p, "quadrature", std::string{"auto"});
    optional<std::string>(p, "azimuth_mapping", std::string{"balanced"});
    optional<int>(p, "quadrature_order", 12);
    optional<int>(p, "lebedev_degree", 41);
    return p;
  }

private:
  input_property<tensor4, property_traits> const &unknown_input() {
    auto const source = connection_source::parse(base::template get_parameter<std::string>("unknown_source"));
    return base::template add_input<tensor4>(source.material, source.property, EdgeKind::Global);
  }

  static tensor4 product(tensor4 const &A, tensor4 const &B) { return tmech::dcontract(A, B); }

  /// Represent a linear directional map in the declared tensor space. No finite differences.
  template <typename F> static tensor8 differential(F &&f) {
    static tensor_space<T, 3> const space({4, tensor_symmetry::minor});
    std::array<T, 36 * 36> matrix{};
    for (std::size_t col = 0; col < 36; ++col) {
      std::array<T, 36> unit{};
      unit[col] = 1;
      tensor4 H;
      space.unpack(unit.data(), H.raw_data());
      tensor4 const d = f(H);
      space.pack(d.raw_data(), matrix.data() + 36 * col);
    }
    tensor8 result;
    space.unpack_derivative(space, matrix.data(), result.raw_data());
    return result;
  }
  static tensor8 const &identity() {
    static tensor8 const I = differential([](tensor4 const &H) { return H; });
    return I;
  }

  void trial() {
    m_C = m_scale * m_U.get();
    T total{};
    for (std::size_t r = 0; r < m_phase.size(); ++r) {
      T const c = m_fraction[r]->get();
      if (!std::isfinite(c) || (!base::checking_perturbation() && c < 0))
        throw std::invalid_argument("self_consistent_residual: invalid volume fraction");
      total += c;
      m_C += c * m_phase[r]->get();
      if (base::want_partials()) {
        base::partial(m_C, *m_phase[r]) = c * identity();
        base::partial(m_C, *m_fraction[r]) = m_phase[r]->get();
      }
    }
    // Independent finite differences leave the simplex. Only the probe may
    // evaluate this smooth extension; unperturbed updates always validate.
    T const tolerance = std::max(T{1e-10}, T{4} * std::numeric_limits<T>::epsilon() * T(m_phase.size()));
    if (!base::checking_perturbation() && std::abs(total - 1) > tolerance)
      throw std::invalid_argument("self_consistent_residual: volume fractions must sum to one");
    if (base::want_partials())
      base::partial(m_C, m_U) = m_scale * identity();
  }
  void reference() {
    m_B = m_isotropic ? isotropic_part(m_C) : m_C;
    if (base::want_partials())
      base::partial(m_B, m_C) = m_isotropic ? differential([](tensor4 const &H) { return isotropic_part(H); }) : identity();
  }
  void polarisation() {
    for (std::size_t r = 0; r < m_P.size(); ++r) {
      if (base::want_partials()) {
        auto const [P, dP] = polarisation::hill_with_derivative<T>(m_rules[r], m_B);
        *m_P[r] = P;
        base::partial(*m_P[r], m_B) = dP;
      } else
        *m_P[r] = polarisation::hill<T>(m_rules[r], m_B);
    }
  }
  void dilute(std::size_t r) {
    tensor4 const D = m_phase[r]->get() - m_B;
    auto &Tr = *m_T[r];
    Tr = tmech::inv(tensor4{sym_identity<T, 3>() + product(*m_P[r], D)});
    if (!base::want_partials())
      return;
    auto const sandwich = [&](tensor4 const &H) { return product(product(Tr, H), Tr); };
    base::partial(Tr, m_B) = differential([&](tensor4 const &H) { return sandwich(product(*m_P[r], H)); });
    base::partial(Tr, *m_P[r]) = differential([&](tensor4 const &H) { return tensor4{-sandwich(product(H, D))}; });
    base::partial(Tr, *m_phase[r]) = -base::partial(Tr, m_B);
  }
  void normalize() {
    tensor4 M;
    for (std::size_t r = 0; r < m_T.size(); ++r)
      M += m_fraction[r]->get() * *m_T[r];
    m_N = tmech::inv(M);
    if (!base::want_partials())
      return;
    for (std::size_t r = 0; r < m_T.size(); ++r) {
      base::partial(m_N, *m_T[r]) =
          differential([&](tensor4 const &H) { return tensor4{-m_fraction[r]->get() * product(product(m_N, H), m_N)}; });
      base::partial(m_N, *m_fraction[r]) = -product(product(m_N, *m_T[r]), m_N);
    }
  }
  void concentration(std::size_t r) {
    *m_A[r] = product(*m_T[r], m_N);
    if (!base::want_partials())
      return;
    base::partial(*m_A[r], m_N) = differential([&](tensor4 const &H) { return product(*m_T[r], H); });
    base::partial(*m_A[r], *m_T[r]) = differential([&](tensor4 const &H) { return product(H, m_N); });
  }
  void residual() {
    m_R = m_C;
    for (std::size_t r = 0; r < m_A.size(); ++r) {
      tensor4 const CA = product(m_phase[r]->get(), *m_A[r]);
      m_R -= m_fraction[r]->get() * CA;
      if (!base::want_partials())
        continue;
      T const factor = -m_fraction[r]->get() / m_scale;
      base::partial(m_R, *m_fraction[r]) = -CA / m_scale;
      base::partial(m_R, *m_phase[r]) = differential([&](tensor4 const &H) { return tensor4{factor * product(H, *m_A[r])}; });
      base::partial(m_R, *m_A[r]) = differential([&](tensor4 const &H) { return tensor4{factor * product(m_phase[r]->get(), H)}; });
    }
    m_R /= m_scale;
    if (base::want_partials())
      base::partial(m_R, m_C) = identity() / m_scale;
  }

  tensor4 &m_C, &m_B, &m_N, &m_R;
  input_property<tensor4, property_traits> const &m_U;
  T m_scale;
  bool m_isotropic{};
  std::vector<input_property<tensor4, property_traits> const *> m_phase;
  std::vector<input_property<T, property_traits> const *> m_fraction;
  std::vector<tensor4 *> m_P, m_T, m_A;
  std::vector<typename mean_field::shape<Traits>::rule> m_rules;
};

} // namespace numsim::materials
#endif
