#ifndef NUMSIM_MATERIALS_REPORT_PLUGIN_NEO_HOOKE_COPY_H
#define NUMSIM_MATERIALS_REPORT_PLUGIN_NEO_HOOKE_COPY_H

#include <cmath>
#include <tmech/tmech.h>
#include "numsim-materials/core/errors.h"
#include "numsim-materials/core/material_base.h"

/// numsim::materials::neo_hooke under a class name of its own, so the plugin of the report test runs its own code
/// on every platform (docs/plugins.md, names of a plugin's classes). Its report must equal the built-in one's.
namespace report_plugin_test {

namespace nm = numsim::materials;

template <typename Traits>
class neo_hooke_copy : public nm::material_base<neo_hooke_copy<Traits>, Traits> {
public:
  using base = nm::material_base<neo_hooke_copy<Traits>, Traits>;
  using value_type = typename base::value_type;
  using input_parameter_controller = typename base::input_parameter_controller;
  using base::Dim;
  using tensor2 = tmech::tensor<value_type, Dim, 2>;
  using tensor4 = tmech::tensor<value_type, Dim, 4>;

  template <typename... Args>
  explicit neo_hooke_copy(Args&&... args)
      : base(std::forward<Args>(args)...),
        m_P(base::template add_output<tensor2>("stress")),
        m_A(base::template add_output<tensor4>("tangent")),
        m_K(base::template get_parameter<value_type>("K")),
        m_G(base::template get_parameter<value_type>("G")),
        m_F(base::template add_input<tensor2>(base::template get_parameter<std::string>("deformation_gradient_source"),
                                              "deformation_gradient", nm::EdgeKind::Global)),
        m_kinematics(base::template get_parameter<std::string>("kinematics_source")),
        m_F_inv(base::template add_input<tensor2>(m_kinematics, "inverse", nm::EdgeKind::Global)),
        m_J(base::template add_input<value_type>(m_kinematics, "determinant", nm::EdgeKind::Global)) {
    base::add_callback(&neo_hooke_copy::update, m_P, m_A).reads(m_F, m_F_inv, m_J).partials(m_P, m_F, m_F_inv, m_J);
    base::unsymmetric_output(m_P);
    base::unsymmetric_output(m_A);
  }

  static input_parameter_controller parameters() {
    input_parameter_controller para{base::parameters()};
    para.template insert<value_type>("K").template add<nm::is_required>();
    para.template insert<value_type>("G").template add<nm::is_required>();
    para.template insert<std::string>("deformation_gradient_source").template add<nm::is_required>();
    para.template insert<std::string>("kinematics_source").template add<nm::is_required>();
    return para;
  }

  void update() {
    const auto& F{m_F.get()};
    const auto& Finv{m_F_inv.get()};
    const value_type J{m_J.get()};
    if (!(J > value_type(0)))
      throw nm::cutback_error("neo_hooke_copy: det F must be positive");
    const value_type lambda{m_K - value_type(2) / value_type(3) * m_G};
    const value_type lnJ{std::log(J)};
    const auto FinvT{tmech::trans(Finv)};
    const auto I{tmech::eye<value_type, Dim, 2>()};
    m_P = m_G * (F - FinvT) + lambda * lnJ * FinvT;
    m_A = m_G * tmech::otimesu(I, I) + (m_G - lambda * lnJ) * tmech::otimesl(FinvT, Finv) +
          lambda * tmech::otimes(FinvT, FinvT);
    if (base::want_partials()) {
      base::partial(m_P, m_F) = m_G * tmech::otimesu(I, I);
      base::partial(m_P, m_F_inv) = (lambda * lnJ - m_G) * tmech::otimesl(I, I);
      base::partial(m_P, m_J) = lambda / J * FinvT;
    }
  }

private:
  tensor2& m_P;
  tensor4& m_A;
  const value_type& m_K;
  const value_type& m_G;
  const nm::input_property<tensor2, nm::property_traits>& m_F;
  const std::string& m_kinematics;
  const nm::input_property<tensor2, nm::property_traits>& m_F_inv;
  const nm::input_property<value_type, nm::property_traits>& m_J;
};

} // namespace report_plugin_test

#endif // NUMSIM_MATERIALS_REPORT_PLUGIN_NEO_HOOKE_COPY_H
