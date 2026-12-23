#ifndef NUMSIM_MATERIALS_DRIVER_DEFORMATION_GRADIENT_DRIVER_H
#define NUMSIM_MATERIALS_DRIVER_DEFORMATION_GRADIENT_DRIVER_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <tmech/tmech.h>
#include "numsim-materials/core/material_context.h"
#include "numsim-materials/core/parameter_helpers.h"
#include "numsim-materials/core/tensor_identities.h"
#include "numsim-materials/driver/material_point.h"
#include "numsim-materials/core/errors.h"
#include "numsim-materials/driver/external_state_source.h"
#include "numsim-materials/driver/load_control.h"
#include "numsim-materials/driver/tangent_error.h"

/// One material point at finite strain under mixed F / P control: Newton on the free components of F.
///
/// The history lives in the graph, as for material_point_driver: step() leaves the converged trial, accept()
/// makes it the start of the next step, reject() returns to the accepted state. The accepted F is the old
/// value of the deformation gradient source. A throw from step() leaves the point failed: accept() throws, reject()
/// recovers. Drivers on one context share its history, as for material_point_driver.
namespace numsim::materials {

template <typename Traits>
class deformation_gradient_driver {
public:
  using value_type = typename Traits::value_type;
  using parameter_handler = typename Traits::ParameterHandler;
  using input_parameter_controller = typename Traits::InputParameterController;
  using tensor2 = tmech::tensor<value_type, 3, 2>;
  using tensor4 = tmech::tensor<value_type, 3, 4>;
  using control = deformation_control<value_type>;

  struct step_result {
    tensor2 F{};
    tensor2 stress{};  ///< first Piola-Kirchhoff
    tensor4 tangent{}; ///< dP/dF
    std::vector<value_type> residuals{}; ///< |M:(P - P*)| before each correction
    bool converged{false};
    value_type time{0}, dt{0};
  };

  static input_parameter_controller parameters() {
    input_parameter_controller para;
    required<std::string>(para, "deformation_gradient_source");    // external_deformation_gradient_source
    required<std::string>(para, "stress_source");                  // material publishing stress_property (P)
    optional<std::string>(para, "tangent_source", std::string{});  // publishing tangent_property (dP/dF); empty: stress_source
    optional<std::string>(para, "stress_property", std::string{"stress"});   // e.g. "damaged_stress"
    optional<std::string>(para, "tangent_property", std::string{"tangent"});
    optional<std::string>(para, "time_source", std::string{});     // external_scalar_source; empty: none
    optional<value_type>(para, "tolerance", value_type{1e-10});    // on |M:(P - P*)| relative to |P|, above roundoff
    optional<int>(para, "max_iter", 25);
    optional<value_type>(para, "fd_step", value_type{1e-7});       // perturbation of F in tangent_error()
    // passed to the material point (same defaults): a fixed point of the graph, e.g. "scs::residual"
    optional<std::string>(para, "residual_source", std::string{});
    optional<value_type>(para, "residual_tolerance", value_type{1e-10});
    optional<int>(para, "max_passes", 100);
    return para;
  }

  deformation_gradient_driver(material_context<Traits> &ctx, parameter_handler parameters)
      : m_parameters(checked(std::move(parameters))), m_point(ctx, point_parameters()),
        m_F(m_point.template input<external_deformation_gradient_source<Traits>>(text("deformation_gradient_source"))),
        m_stress(m_point.template output<tensor2>(text("stress_source"), text("stress_property"))),
        m_tangent(m_point.template output<tensor4>(
            text("tangent_source").empty() ? text("stress_source") : text("tangent_source"),
            text("tangent_property"))),
        m_tolerance(m_parameters.template get<value_type>("tolerance")),
        m_max_iter(m_parameters.template get<int>("max_iter")),
        m_fd_step(m_parameters.template get<value_type>("fd_step")) {
    if (m_max_iter < 0 || !(m_tolerance >= 0) || !std::isfinite(m_tolerance) || !(m_fd_step > 0) ||
        !std::isfinite(m_fd_step))
      throw fatal_error("deformation_gradient_driver: max_iter and finite tolerance must be >= 0, finite fd_step > 0");
    if (!text("time_source").empty())
      m_time = &m_point.template input<external_scalar_source<Traits>>(text("time_source"));
  }

  /// Prescribed components of F from `F`, stress-controlled ones from `P`, from the accepted F.
  /// Leaves the converged trial in the graph: accept() or reject() next.
  step_result step(tensor2 const &F, tensor2 const &P, control const &c, value_type time, value_type dt) {
    auto const &M{c.stress_projector()};
    tensor4 const N{c.deformation_projector()};
    tensor2 const start{accepted_F()};
    step_result res{.F = tmech::dcontract(N, c.prescribed_F(F)) + tmech::dcontract(M, start), .time = time, .dt = dt};
    for (int it{0}; it <= m_max_iter; ++it) {
      evaluate(res.F, time, dt);
      res.stress = m_stress;
      res.tangent = m_tangent;
      tensor2 const r{tmech::dcontract(M, tensor2{res.stress - P})};
      res.residuals.push_back(tmech::norm(r));
      auto const stiffness{tmech::norm(res.tangent)};
      // as for small strain: the step's own stress scale when P passes through zero
      auto const scale{std::max({tmech::norm(res.stress), tmech::norm(tensor2{tmech::dcontract(M, P)}),
                                 stiffness * tmech::norm(tensor2{res.F - start})})};
      // near F = I, P is a difference of O(|dP/dF| |F|) terms: the residual cannot fall below their roundoff
      auto const roundoff{2 * std::numeric_limits<value_type>::epsilon() * stiffness * tmech::norm(res.F)};
      if (std::isfinite(scale) && std::isfinite(roundoff) &&
          res.residuals.back() <= std::max(m_tolerance * scale, roundoff)) {
        res.converged = true;
        break;
      }
      if (it == m_max_iter)
        break; // the result stays the evaluated trial
      tensor4 const A{tmech::dcontract(tensor4{tmech::dcontract(M, res.tangent)}, M) + N};
      res.F = tmech::eval(res.F - tmech::dcontract(tensor4{tmech::invf(A)}, r));
    }
    return res;
  }

  /// The trial of step() becomes the start of the next step.
  void accept() { m_point.accept(); }

  /// Back to the accepted state.
  void reject() { m_point.reset(); }

  /// Error of dP/dF of the trial `res` against central differences, relative to the differences, before accept().
  /// Absolute error at zero stress and zero reference tangent. Restore the trial after a perturbation throws.
  value_type tangent_error(step_result const &res) {
    return detail::tangent_error(res.F, res.stress, res.tangent, m_fd_step, materials::full_basis<value_type>(),
                                 [&](tensor2 const &x) -> tensor2 const & {
                                   evaluate(x, res.time, res.dt);
                                   return m_stress;
                                 });
  }

  [[nodiscard]] tensor2 const &accepted_F() const noexcept { return m_F.deformation_gradient().old_value(); }

  [[nodiscard]] material_point<Traits> &point() noexcept { return m_point; }

private:
  static parameter_handler checked(parameter_handler parameters) {
    static auto const check{deformation_gradient_driver::parameters()};
    check.check_parameter(parameters);
    return parameters;
  }

  std::string const &text(std::string const &key) const { return m_parameters.template get<std::string>(key); }

  /// The point's inputs (the F source and the optional time source) and residual settings.
  parameter_handler point_parameters() const {
    std::vector<std::string> inputs{text("deformation_gradient_source")};
    if (!text("time_source").empty())
      inputs.push_back(text("time_source"));
    parameter_handler out;
    out.template insert<std::vector<std::string>>("inputs", std::move(inputs));
    out.template insert<std::string>("residual_source", text("residual_source"));
    out.template insert<value_type>("residual_tolerance", m_parameters.template get<value_type>("residual_tolerance"));
    out.template insert<int>("max_passes", m_parameters.template get<int>("max_passes"));
    return out;
  }

  void evaluate(tensor2 const &F, value_type time, value_type dt) {
    m_point.reset();
    auto const J{tmech::det(F)};
    if (!std::isfinite(J) || J <= 0) {
      m_point.context().mark_failed();
      throw cutback_error("deformation_gradient_driver: det F must be positive and finite");
    }
    m_F.bind(tensor2{accepted_F()}, F);
    if (m_time)
      m_time->bind(time, time + dt);
    m_point.evaluate();
  }

  parameter_handler m_parameters;
  material_point<Traits> m_point;
  external_deformation_gradient_source<Traits> &m_F;
  external_scalar_source<Traits> *m_time{nullptr};
  tensor2 const &m_stress;
  tensor4 const &m_tangent;
  value_type m_tolerance;
  int m_max_iter;
  value_type m_fd_step;
};

} // namespace numsim::materials

#endif // NUMSIM_MATERIALS_DRIVER_DEFORMATION_GRADIENT_DRIVER_H
