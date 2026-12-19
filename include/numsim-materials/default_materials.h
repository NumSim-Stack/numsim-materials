#ifndef DEFAULT_MATERIALS_H
#define DEFAULT_MATERIALS_H

#include "numsim-materials/core/register_type.h"
#include <numsim-core/object_registry.h>
#include "numsim-materials/core/material_base.h"
#include "numsim-materials/solvers/backward_euler.h"
#include "numsim-materials/solvers/local_newton.h"
#include "numsim-materials/solvers/rk_integrator.h"
#include "numsim-materials/solvers/system.h"
#include "numsim-materials/solvers/vector_newton.h"
#include "numsim-materials/materials/scalar_stepper.h"
#include "numsim-materials/materials/constant_scalar.h"
#include "numsim-materials/materials/scalar_split.h"
#include "numsim-materials/materials/props_scalar.h"
#include "numsim-materials/materials/j2_plasticity.h"
#include "numsim-materials/materials/j2_rk_plasticity.h"
#include "numsim-materials/materials/j2_kinematic_plasticity.h"
#include "numsim-materials/materials/drucker_prager_plasticity.h"
#include "numsim-materials/materials/linear_isotropic_hardening.h"
#include "numsim-materials/materials/exponential_isotropic_hardening.h"
#include "numsim-materials/materials/linear_damage_law.h"
#include "numsim-materials/materials/curing_rate.h"
#include "numsim-materials/materials/strain_energy_state_function.h"
#include "numsim-materials/materials/vector_strain_state_function.h"
#include "numsim-materials/materials/isotropic_tangent.h"
#include "numsim-materials/materials/linear_elasticity.h"
#include "numsim-materials/materials/eshelby_cylinder.h"
#include "numsim-materials/materials/eshelby_ellipsoid.h"
#include "numsim-materials/materials/eshelby_sphere.h"
#include "numsim-materials/materials/eshelby_spheroid.h"
#include "numsim-materials/materials/depolarisation_cylinder.h"
#include "numsim-materials/materials/depolarisation_ellipsoid.h"
#include "numsim-materials/materials/depolarisation_sphere.h"
#include "numsim-materials/materials/depolarisation_spheroid.h"
#include "numsim-materials/materials/isotropic_moduli.h"
#include "numsim-materials/materials/poisson_ratio_from_moduli.h"
#include "numsim-materials/materials/phase.h"
#include "numsim-materials/materials/mean_field_strain.h"
#include "numsim-materials/materials/mean_field_composite_local_linear.h"
#include "numsim-materials/materials/mean_field_composite_local_nonlinear.h"
#include "numsim-materials/materials/mean_field_composite_global.h"
#include "numsim-materials/materials/self_consistent_residual.h"
#include "numsim-materials/materials/short_fibre_composite.h"
#include "numsim-materials/materials/incremental_linear_elasticity.h"
#include "numsim-materials/materials/thermal_eigenstrain.h"
#include "numsim-materials/materials/kamal_sourour_rate.h"
#include "numsim-materials/materials/power_damage_law.h"
#include "numsim-materials/materials/saturation_damage_law.h"
#include "numsim-materials/materials/peerlings_damage_law.h"
#include "numsim-materials/materials/elastic_strain.h"
#include "numsim-materials/materials/deformation_gradient_kinematics.h"
#include "numsim-materials/materials/log_strain.h"
#include "numsim-materials/materials/kirchhoff_to_first_piola.h"
#include "numsim-materials/materials/seth_hill_strain.h"
#include "numsim-materials/materials/lagrangian_stress_to_first_piola.h"
#include "numsim-materials/materials/neo_hooke.h"
#include "numsim-materials/materials/saint_venant_kirchhoff.h"
#include "numsim-materials/materials/linear_stress.h"
#include "numsim-materials/materials/autocatalytic_reaction.h"
#include "numsim-materials/materials/tensor_component_stepper.h"
#include "numsim-materials/materials/scalar_identity_weight.h"
#include "numsim-materials/materials/scalar_complement_weight.h"
#include "numsim-materials/materials/weighted_sum.h"
#include "numsim-materials/materials/von_mises_state_function.h"
#include "numsim-materials/materials/strain_threshold_yield.h"
#include "numsim-materials/materials/exponential_damage_law.h"
#include "numsim-materials/materials/isotropic_damage.h"
#include "numsim-materials/postprocessing/property_console_logger.h"

namespace numsim::materials {

/// Material factory alias: maps string keys to material constructors and schemas.
template<typename Traits>
using material_factory = numsim_core::object_registry<
    material_interface<Traits>,
    typename Traits::InputParameterController,
    typename Traits::ParameterHandler,
    typename Traits::PropertyHandler,
    typename Traits::MaterialHandler>;

/// Default 3D trait policy (alias for material_policy_default).
using material_policy_3d = material_policy_default;

/// Default 2D trait policy.
struct material_policy_2d {
  using PropertyHandler = material_policy_default::PropertyHandler;
  using ParameterHandler = material_policy_default::ParameterHandler;
  using MaterialHandler = material_policy_default::MaterialHandler;
  using InputParameterController = material_policy_default::InputParameterController;
  using value_type = double;
  static constexpr std::size_t Dim = 2;
};

// --- Registration macros ---

// --- Registration macros ---

#define NUMSIM_CONCAT_IMPL(X, Y) X##Y
#define NUMSIM_CONCAT(X, Y) NUMSIM_CONCAT_IMPL(X, Y)

/// Register a material class using static initialization.
/// Place in a .cpp file alongside the explicit template instantiation.
///
/// Usage (in my_material.cpp):
///   template class my_material<material_policy_3d>;
///   NUMSIM_REGISTER_MATERIAL(material_factory<material_policy_3d>,
///                             my_material<material_policy_3d>, "my_material")
#define NUMSIM_REGISTER_MATERIAL(factory_type, classname, key) \
  namespace { \
    static const bool NUMSIM_CONCAT(numsim_reg_, __COUNTER__) = \
      numsim::materials::register_type_static<classname, factory_type>(key); \
  }

/// Register all built-in types for a given Traits policy.
/// Call once at startup before using create_from_json().
template<typename Traits>
void register_default_materials() {
  auto& factory = material_factory<Traits>::instance();
  numsim::materials::register_type_checked<scalar_stepper<Traits>>(factory, "scalar_stepper");
  numsim::materials::register_type_checked<linear_elasticity<Traits>>(factory, "linear_elasticity");
  numsim::materials::register_type_checked<isotropic_moduli<Traits>>(factory, "isotropic_moduli");
  numsim::materials::register_type_checked<poisson_ratio_from_moduli<Traits>>(factory, "poisson_ratio_from_moduli");
  if constexpr (Traits::Dim == 3) { // closed-form Eshelby tensors exist for three dimensions
    numsim::materials::register_type_checked<eshelby_sphere<Traits>>(factory, "eshelby_sphere");
    numsim::materials::register_type_checked<eshelby_cylinder<Traits>>(factory, "eshelby_cylinder");
    numsim::materials::register_type_checked<eshelby_spheroid<Traits>>(factory, "eshelby_spheroid");
    numsim::materials::register_type_checked<eshelby_ellipsoid<Traits>>(factory, "eshelby_ellipsoid");
    numsim::materials::register_type_checked<depolarisation_sphere<Traits>>(factory, "depolarisation_sphere");
    numsim::materials::register_type_checked<depolarisation_cylinder<Traits>>(factory, "depolarisation_cylinder");
    numsim::materials::register_type_checked<depolarisation_spheroid<Traits>>(factory, "depolarisation_spheroid");
    numsim::materials::register_type_checked<depolarisation_ellipsoid<Traits>>(factory, "depolarisation_ellipsoid");
    numsim::materials::register_type_checked<self_consistent_residual<Traits>>(factory, "self_consistent_residual");
    numsim::materials::register_type_checked<mean_field_composite_global<Traits>>(factory, "mean_field_composite_global");
    numsim::materials::register_type_checked<mean_field_strain<Traits>>(factory, "mean_field_strain");
    numsim::materials::register_type_checked<short_fibre_composite<Traits>>(factory, "short_fibre_composite");
  }
  numsim::materials::register_type_checked<phase<Traits>>(factory, "phase");
  numsim::materials::register_type_checked<mean_field_composite_local_linear<Traits>>(factory, "mean_field_composite_local_linear");
  numsim::materials::register_type_checked<mean_field_composite_local_nonlinear<Traits>>(factory, "mean_field_composite_local_nonlinear");
  numsim::materials::register_type_checked<incremental_linear_elasticity<Traits>>(factory, "incremental_linear_elasticity");
  numsim::materials::register_type_checked<thermal_eigenstrain<Traits>>(factory, "thermal_eigenstrain");
  numsim::materials::register_type_checked<kamal_sourour_rate<Traits>>(factory, "kamal_sourour_rate");
  numsim::materials::register_type_checked<power_damage_law<Traits>>(factory, "power_damage_law");
  numsim::materials::register_type_checked<saturation_damage_law<Traits>>(factory, "saturation_damage_law");
  numsim::materials::register_type_checked<peerlings_damage_law<Traits>>(factory, "peerlings_damage_law");
  numsim::materials::register_type_checked<elastic_strain<Traits>>(factory, "elastic_strain");
  numsim::materials::register_type_checked<deformation_gradient_kinematics<Traits>>(factory, "deformation_gradient_kinematics");
  numsim::materials::register_type_checked<log_strain<Traits>>(factory, "log_strain");
  numsim::materials::register_type_checked<kirchhoff_to_first_piola<Traits>>(factory, "kirchhoff_to_first_piola");
  numsim::materials::register_type_checked<seth_hill_strain<Traits>>(factory, "seth_hill_strain");
  numsim::materials::register_type_checked<lagrangian_stress_to_first_piola<Traits>>(factory, "lagrangian_stress_to_first_piola");
  numsim::materials::register_type_checked<saint_venant_kirchhoff<Traits>>(factory, "saint_venant_kirchhoff");
  numsim::materials::register_type_checked<neo_hooke<Traits>>(factory, "neo_hooke");
  numsim::materials::register_type_checked<constant_scalar<Traits>>(factory, "constant_scalar");
  numsim::materials::register_type_checked<scalar_split<Traits>>(factory, "scalar_split");
  numsim::materials::register_type_checked<props_scalar<Traits>>(factory, "props_scalar");

  // Plasticity. Each model is its own class -- j2_plasticity,
  // j2_rk_plasticity and drucker_prager_plasticity -- rather than a template
  // over the yield-function type, so the registrable names are the classes.
  numsim::materials::register_type_checked<j2_plasticity<Traits>>(factory, "j2_plasticity");
  numsim::materials::register_type_checked<j2_rk_plasticity<Traits>>(factory, "j2_rk_plasticity");
  // Kinematic hardening on vector_newton: the solver is named by solver_source
  // and must be a vector_newton with graph_driven = false (see the header).
  numsim::materials::register_type_checked<j2_kinematic_plasticity<Traits>>(factory,
      "j2_kinematic_plasticity");

  // Drucker-Prager was held back while its cone parameters arrived inside a
  // C++ "yield_function" object the JSON reader could not convert: a document
  // naming it would have got a DEFAULT-constructed one -- eta = beta = k = 0 --
  // which builds, runs, never yields, and is indistinguishable from
  // elasticity. #43 made eta, beta and K_bulk plain required scalars, so a
  // deck now either supplies them or gets a named missing-parameter error.
  // That was the stated condition for registering it (closes #33).
  numsim::materials::register_type_checked<drucker_prager_plasticity<Traits>>(factory,
      "drucker_prager_plasticity");

  numsim::materials::register_type_checked<linear_isotropic_hardening<Traits>>(factory,
      "linear_isotropic_hardening");
  numsim::materials::register_type_checked<exponential_isotropic_hardening<Traits>>(factory,
      "exponential_isotropic_hardening");
  numsim::materials::register_type_checked<linear_damage_law<Traits>>(factory, "linear_damage_law");
  numsim::materials::register_type_checked<curing_rate<Traits>>(factory, "curing_rate");
  numsim::materials::register_type_checked<strain_energy_state_function<Traits>>(factory,
      "strain_energy_state_function");
  numsim::materials::register_type_checked<vector_strain_state_function<Traits>>(factory,
      "vector_strain_state_function");
  numsim::materials::register_type_checked<isotropic_tangent<Traits>>(factory, "isotropic_tangent");
  numsim::materials::register_type_checked<linear_stress<Traits>>(factory, "linear_stress");
  numsim::materials::register_type_checked<autocatalytic_reaction<Traits>>(factory, "autocatalytic_reaction");
  numsim::materials::register_type_checked<backward_euler<Traits>>(factory, "backward_euler");
  // local_newton is the solver every return map names through "solver_source".
  // Registering the plasticity classes without it leaves them unreachable from
  // a document anyway: the deck can name j2_plasticity but not the solver it
  // requires.
  numsim::materials::register_type_checked<local_newton<Traits>>(factory, "local_newton");
  numsim::materials::register_type_checked<tensor_component_stepper<1, Traits>>(factory, "tensor_component_stepper_rank1");
  numsim::materials::register_type_checked<tensor_component_stepper<2, Traits>>(factory, "tensor_component_stepper_rank2");
  numsim::materials::register_type_checked<scalar_identity_weight<Traits>>(factory, "scalar_identity_weight");
  numsim::materials::register_type_checked<scalar_complement_weight<Traits>>(factory, "scalar_complement_weight");
  numsim::materials::register_type_checked<weighted_sum<Traits>>(factory, "weighted_sum");
  numsim::materials::register_type_checked<property_console_logger<Traits>>(factory, "property_console_logger");
  numsim::materials::register_type_checked<von_mises_state_function<Traits>>(factory, "von_mises_state_function");
  numsim::materials::register_type_checked<strain_threshold_yield<Traits>>(factory, "strain_threshold_yield");
  numsim::materials::register_type_checked<exponential_damage_law<Traits>>(factory, "exponential_damage_law");
  numsim::materials::register_type_checked<isotropic_damage<Traits>>(factory, "isotropic_damage");
  // A single registered type covers every unknown combination — the layout is
  // dispatched from the "unknowns" parameter, not baked into the template.
  numsim::materials::register_type_checked<vector_newton<Traits>>(factory, "vector_newton");
  // unknowns and equations from any nodes, solved by the engine (#218)
  numsim::materials::register_type_checked<residual_system<Traits>>(factory, "system");
  // Unregistered until now, so the whole Runge-Kutta family -- every explicit
  // and implicit tableau -- was unreachable from a document. Nothing caught it
  // because the conformance scan looked only at materials/, not solvers/.
  numsim::materials::register_type_checked<rk_integrator<Traits>>(factory, "rk_integrator");
}

} // namespace numsim::materials

#endif // DEFAULT_MATERIALS_H
