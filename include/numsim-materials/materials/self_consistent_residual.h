#ifndef NUMSIM_MATERIALS_SELF_CONSISTENT_RESIDUAL_H
#define NUMSIM_MATERIALS_SELF_CONSISTENT_RESIDUAL_H

#include "numsim-materials/core/isotropize.h"
#include "numsim-materials/core/material_base.h"
#include "numsim-materials/mean_field/self_consistent.h"
#include "numsim-materials/mean_field/isotropic_hill_gradient.h"
#include <memory>
#include <limits>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace numsim::materials {

/// SCS equations for a rank-four, minor-symmetric unknown of a graph system.
/// C = sum(c_r C_r) + scale * correction; residual = (C - sum(c_r C_r:A_r))/scale.
/// All local partials are analytical; the graph assembles the Newton and implicit derivatives.
/// Shapes and quadrature rules are fixed parameters, not differentiation inputs.
/// The private Picard kernel can omit partial storage. Public graph nodes
/// retain it even for Picard because callers may request sensitivities.
template <typename Traits, bool WithPartials = true>
class self_consistent_residual final : public material_base<self_consistent_residual<Traits, WithPartials>, Traits> {
public:
  using base = material_base<self_consistent_residual<Traits, WithPartials>, Traits>;
  using T = typename base::value_type;
  using tensor4 = tmech::tensor<T, 3, 4>;
  using spec = object_spec<typename base::parameter_handler>;
  static_assert(base::Dim == 3);

  template <typename... Args>
  explicit self_consistent_residual(Args &&...args)
      : base(std::forward<Args>(args)...), m_C(base::template add_output<tensor4>("tangent")),
        m_B(base::template add_output<tensor4>("reference_tangent")), m_N(base::template add_output<tensor4>("normalization_inverse")),
        m_R(base::template add_output<tensor4>("residual")), m_U(unknown_input()), m_scale(base::template get_parameter<T>("scale")) {
    if (!(m_scale > 0) || !std::isfinite(m_scale))
      throw std::invalid_argument("self_consistent_residual: scale must be finite and positive");
    auto const options = mean_field::self_consistent_options::read(base::m_parameter_handler);
    m_isotropic = options.reference == mean_field::reference_medium::isotropised;
    base::require_minor(m_U);
    auto const &names = base::template get_parameter<std::vector<std::string>>("phases");
    auto const &shapes = base::template get_parameter<std::map<std::string, spec>>("shapes");
    if (names.empty())
      throw std::invalid_argument("self_consistent_residual: needs at least one phase");
    for (auto const &name : names) {
      auto it = shapes.find(name);
      if (it == shapes.end())
        throw std::invalid_argument("self_consistent_residual: no shape for phase '" + name + "'");
      m_rules.add(mean_field::shape_registry<Traits>().make(it->second)->polarisation_rule(options.scheme));
      m_phase.push_back(&base::template add_input<tensor4>(name, "tangent", EdgeKind::Global));
      base::require_minor(*m_phase.back());
      m_fraction.push_back(&base::template add_input<T>(name, "volume_fraction", EdgeKind::Global));
      m_P.push_back(&base::template add_output<tensor4>("polarisation_" + name));
      m_T.push_back(&base::template add_output<tensor4>("dilute_" + name));
      m_A.push_back(&base::template add_output<tensor4>("concentration_" + name));
    }
    if (m_isotropic) {
      m_values.resize(m_P.size());
      for (std::size_t r = 0; r < m_P.size(); ++r)
        if (m_rules.first(r) == r)
          m_values[r] = std::make_unique<value_cache>(m_rules[r]);
    }
    auto wire = [this](auto fn, tensor4 &out, auto const &...inputs) {
      auto cb = base::add_callback(fn, out).reads(inputs...);
      if constexpr (WithPartials)
        cb.partials(out, inputs...);
    };
    wire(&self_consistent_residual::trial, m_C, m_U, m_phase, m_fraction);
    wire(&self_consistent_residual::reference, m_B, m_C);
    auto p = base::add_callback(&self_consistent_residual::polarisation, m_P).reads(m_B);
    if constexpr (WithPartials) {
      if (m_isotropic)
        m_gradients.resize(m_P.size());
      for (auto out : m_P)
        p.partials(*out, m_B);
      p.fills_partials(&self_consistent_residual::polarisation_partials);
    }
    for (std::size_t r = 0; r < m_T.size(); ++r)
      wire([this, r] { dilute(r); }, *m_T[r], m_B, *m_P[r], *m_phase[r]);
    wire(&self_consistent_residual::normalize, m_N, m_T, m_fraction);
    for (std::size_t r = 0; r < m_A.size(); ++r)
      wire([this, r] { concentration(r); }, *m_A[r], *m_T[r], m_N);
    wire(&self_consistent_residual::residual, m_R, m_C, m_phase, m_fraction, m_A);
  }

  static typename base::input_parameter_controller parameters() {
    auto p = base::parameters();
    required<std::vector<std::string>>(p, "phases");
    required<std::map<std::string, spec>>(p, "shapes");
    required<std::string>(p, "unknown_source");
    optional<T>(p, "scale", T{1});
    mean_field::self_consistent_options::declare(p);
    return p;
  }

private:
  input_property<tensor4, property_traits> const &unknown_input() {
    auto const source = connection_source::parse(base::template get_parameter<std::string>("unknown_source"));
    return base::template add_input<tensor4>(source.material, source.property, EdgeKind::Global);
  }

  static tensor4 product(tensor4 const &A, tensor4 const &B) { return tmech::dcontract(A, B); }

  static tensor4 const& I() { return sym_identity<T, 3>(); }

  void trial() {
    m_C = m_scale * m_U.get();
    T total{};
    for (std::size_t r = 0; r < m_phase.size(); ++r) {
      T const c = m_fraction[r]->get();
      if (!std::isfinite(c) || (!base::checking_perturbation() && c < 0))
        throw std::invalid_argument("self_consistent_residual: invalid volume fraction");
      total += c;
      m_C += c * m_phase[r]->get();
      if (base::want_partial(m_C, *m_phase[r]))
        mean_field::sandwich_derivative(base::partial(m_C, *m_phase[r]), I(), I(), c);
      if (base::want_partial(m_C, *m_fraction[r]))
        base::partial(m_C, *m_fraction[r]) = m_phase[r]->get();
    }
    // Independent finite differences leave the simplex. Only the probe may
    // evaluate this smooth extension; unperturbed updates always validate.
    T const tolerance = std::max(T{1e-10}, T{4} * std::numeric_limits<T>::epsilon() * T(m_phase.size()));
    if (!base::checking_perturbation() && std::abs(total - 1) > tolerance)
      throw std::invalid_argument("self_consistent_residual: volume fractions must sum to one");
    if (base::want_partial(m_C, m_U))
      mean_field::sandwich_derivative(base::partial(m_C, m_U), I(), I(), m_scale);
  }
  void reference() {
    m_B = m_isotropic ? isotropic_part(m_C) : m_C;
    if (!base::want_partials()) return;
    auto& derivative = base::partial(m_B, m_C);
    if (!m_isotropic) {
      mean_field::sandwich_derivative(derivative, I(), I());
      return;
    }
    auto const& V = vol_projector<T, 3>();
    auto const& D = dev_projector<T, 3>();
    derivative = tmech::otimes(V, V) + tmech::otimes(D, D) / T{5};
  }
  void polarisation() {
    for (std::size_t r = 0; r < m_P.size(); ++r) {
      auto const first = m_rules.first(r);
      if (first != r)
        *m_P[r] = *m_P[first];
      else if (use_isotropic_moments())
        m_values[r]->evaluate(*m_P[r], m_B(0, 1, 0, 1), m_B(0, 0, 0, 0));
      else
        *m_P[r] = polarisation::hill<T>(m_rules[r], m_B);
    }
  }
  void polarisation_partials() {
    // Leave the published P unchanged when differentiating after convergence.
    for (std::size_t r = 0; r < m_P.size(); ++r) {
      if (!base::want_partial(*m_P[r], m_B))
        continue;
      auto const first = m_rules.first(r);
      auto &dP = base::partial(*m_P[r], m_B);
      if (first != r && base::want_partial(*m_P[first], m_B)) {
        dP = base::partial(*m_P[first], m_B);
      } else if (use_isotropic_moments()) {
        auto &cache = m_gradients[first];
        if (!cache)
          cache = std::make_unique<gradient_cache>(m_rules[first]);
        cache->evaluate(dP, m_B(0, 1, 0, 1), m_B(0, 0, 0, 0));
      } else {
        polarisation::hill_derivative_into<T>(m_rules[r], m_B, dP);
      }
    }
  }
  // Local partial checks perturb B outside the isotropic subspace. Use the
  // general acoustic inverse there and for ill-conditioned trial states.
  bool use_isotropic_moments() const {
    if (!m_isotropic || base::checking_perturbation())
      return false;
    T const shear = std::abs(m_B(0, 1, 0, 1)), axial = std::abs(m_B(0, 0, 0, 0));
    return std::min(shear, axial) >= std::numeric_limits<T>::min() &&
           std::min(shear, axial) > std::sqrt(std::numeric_limits<T>::epsilon()) * std::max(shear, axial);
  }
  void dilute(std::size_t r) {
    tensor4 const D = m_phase[r]->get() - m_B;
    auto &Tr = *m_T[r];
    Tr = mean_field::dilute_from_hill(*m_P[r], D);
    if (!base::want_partials()) return;
    auto const TP = product(Tr, *m_P[r]);
    if (base::want_partial(Tr, m_B))
      mean_field::sandwich_derivative(base::partial(Tr, m_B), TP, Tr);
    if (base::want_partial(Tr, *m_P[r]))
      mean_field::sandwich_derivative(base::partial(Tr, *m_P[r]), Tr, product(D, Tr), T{-1});
    if (base::want_partial(Tr, *m_phase[r]))
      mean_field::sandwich_derivative(base::partial(Tr, *m_phase[r]), TP, Tr, T{-1});
  }
  void normalize() {
    tensor4 M;
    for (std::size_t r = 0; r < m_T.size(); ++r)
      M += m_fraction[r]->get() * *m_T[r];
    m_N = tmech::inv(M);
    if (!base::want_partials())
      return;
    for (std::size_t r = 0; r < m_T.size(); ++r) {
      if (base::want_partial(m_N, *m_T[r]))
        mean_field::sandwich_derivative(base::partial(m_N, *m_T[r]), m_N, m_N, -m_fraction[r]->get());
      if (base::want_partial(m_N, *m_fraction[r]))
        base::partial(m_N, *m_fraction[r]) = -product(product(m_N, *m_T[r]), m_N);
    }
  }
  void concentration(std::size_t r) {
    *m_A[r] = product(*m_T[r], m_N);
    if (!base::want_partials())
      return;
    mean_field::sandwich_derivative(base::partial(*m_A[r], m_N), *m_T[r], I());
    mean_field::sandwich_derivative(base::partial(*m_A[r], *m_T[r]), I(), m_N);
  }
  void residual() {
    m_R = m_C;
    for (std::size_t r = 0; r < m_A.size(); ++r) {
      tensor4 const CA = product(m_phase[r]->get(), *m_A[r]);
      m_R -= m_fraction[r]->get() * CA;
      if (!base::want_partials())
        continue;
      T const factor = -m_fraction[r]->get() / m_scale;
      if (base::want_partial(m_R, *m_fraction[r]))
        base::partial(m_R, *m_fraction[r]) = -CA / m_scale;
      if (base::want_partial(m_R, *m_phase[r]))
        mean_field::sandwich_derivative(base::partial(m_R, *m_phase[r]), I(), *m_A[r], factor);
      if (base::want_partial(m_R, *m_A[r]))
        mean_field::sandwich_derivative(base::partial(m_R, *m_A[r]), m_phase[r]->get(), I(), factor);
    }
    m_R /= m_scale;
    if (base::want_partial(m_R, m_C))
      mean_field::sandwich_derivative(base::partial(m_R, m_C), I(), I(), T{1} / m_scale);
  }

  tensor4 &m_C, &m_B, &m_N, &m_R;
  input_property<tensor4, property_traits> const &m_U;
  T m_scale;
  bool m_isotropic{};
  std::vector<input_property<tensor4, property_traits> const *> m_phase;
  std::vector<input_property<T, property_traits> const *> m_fraction;
  std::vector<tensor4 *> m_P, m_T, m_A;
  mean_field::phase_rules<Traits> m_rules;
  using value_cache = mean_field::isotropic_hill_value<T>;
  std::vector<std::unique_ptr<value_cache>> m_values;
  using gradient_cache = mean_field::isotropic_hill_gradient<T>;
  std::vector<std::unique_ptr<gradient_cache>> m_gradients;
};

} // namespace numsim::materials
#endif
