#ifndef VON_MISES_STATE_FUNCTION_H
#define VON_MISES_STATE_FUNCTION_H

#include <algorithm>
#include <cmath>
#include <tmech/tmech.h>
#include "numsim-materials/core/errors.h"
#include "numsim-materials/core/material_base.h"
#include "numsim-materials/core/parameter_helpers.h"

namespace numsim::materials {

/// Computes von Mises equivalent strain from a strain tensor.
///
/// Outputs:
///   "equivalent_strain"    — scalar: sqrt(2/3 * dev(eps) : dev(eps))
///   "d_equivalent_strain"  — tensor2: gradient d(eps_eq)/d(eps)
///
/// Inputs:
///   strain_source::strain_property  — tensor2 strain (default property "strain")
template <typename Traits>
class von_mises_state_function final
    : public material_base<von_mises_state_function<Traits>, Traits> {
public:
  using base = material_base<von_mises_state_function<Traits>, Traits>;
  using value_type = typename base::value_type;
  using input_parameter_controller = typename base::input_parameter_controller;
  static constexpr auto Dim = base::Dim;
  using tensor2 = tmech::tensor<value_type, Dim, 2>;

  template <typename... Args>
  explicit von_mises_state_function(Args&&... args)
      : base(std::forward<Args>(args)...),
        m_eps_eq(base::template add_output<value_type>("equivalent_strain")),
        m_deps_eq(base::template add_output<tensor2>(
            "d_equivalent_strain")),
        m_strain_source(base::template get_parameter<std::string>("strain_source")),
        m_strain(base::template add_input<tensor2>(
            m_strain_source, base::template get_parameter<std::string>("strain_property"), EdgeKind::Global))
  {
    base::add_callback(&von_mises_state_function::compute, m_eps_eq, m_deps_eq).reads(m_strain).partials(m_eps_eq, m_strain);
  }

  static input_parameter_controller parameters() {
    input_parameter_controller para{base::parameters()};
    required<std::string>(para, "strain_source");
    optional<std::string>(para, "strain_property", std::string{"strain"});
    return para;
  }

  void compute() {
    const auto& eps = m_strain.get();
    const auto I = tmech::eye<value_type, Dim, 2>();
    const auto trace_eps = tmech::trace(eps);
    const tensor2 dev_eps{eps - (trace_eps / value_type{Dim}) * I};
    value_type scale{0};
    for (auto component : dev_eps) {
      if (!std::isfinite(component))
        throw cutback_error("von Mises equivalent strain has a nonfinite deviator");
      scale = std::max(scale, std::abs(component));
    }

    // Scale before squaring so both the norm and gradient stay valid at small positive strains.
    if (scale > 0) {
      const tensor2 scaled{dev_eps / scale};
      const value_type factor{2.0 / 3.0};
      const auto scaled_eq = std::sqrt(factor * tmech::dcontract(scaled, scaled));
      m_eps_eq = scale * scaled_eq;
      if (!std::isfinite(m_eps_eq))
        throw cutback_error("von Mises equivalent strain is nonfinite");
      m_deps_eq = (factor / scaled_eq) * scaled;
    } else {
      m_eps_eq = 0;
      m_deps_eq = tensor2{};
    }
    if (base::want_partials())
      base::partial(m_eps_eq, m_strain) = m_deps_eq;
  }

private:
  value_type& m_eps_eq;
  tensor2& m_deps_eq;
  const std::string& m_strain_source;
  const input_property<tensor2, property_traits>& m_strain;
};

} // namespace numsim::materials

#endif // VON_MISES_STATE_FUNCTION_H
