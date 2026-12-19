#include <gtest/gtest.h>
#include <type_traits>
#include <cmath>
#include <limits>
#include <utility>
#include <stdexcept>
#include <tmech/tmech.h>
#include "numsim-materials/core/material_context.h"
#include "numsim-materials/materials/constant_scalar.h"
#include "numsim-materials/materials/deformation_gradient_kinematics.h"
#include "numsim-materials/materials/eshelby_spheroid.h"
#include "numsim-materials/materials/isotropic_moduli.h"
#include "numsim-materials/materials/isotropic_tangent.h"
#include "numsim-materials/materials/j2_plasticity.h"
#include "numsim-materials/materials/lagrangian_stress_to_first_piola.h"
#include "numsim-materials/materials/linear_isotropic_hardening.h"
#include "numsim-materials/materials/linear_stress.h"
#include "numsim-materials/materials/mean_field_composite_global.h"
#include "numsim-materials/materials/phase.h"
#include "numsim-materials/materials/neo_hooke.h"
#include "numsim-materials/materials/saint_venant_kirchhoff.h"
#include "numsim-materials/materials/seth_hill_strain.h"
#include "numsim-materials/solvers/local_newton.h"
#include "numsim-materials/driver/deformation_gradient_driver.h"
#include "numsim-materials/driver/external_state_source.h"
#include "test_support.h"

namespace {

namespace nm = numsim::materials;
namespace u = numsim::materials::umat;

using policy = nm::material_policy_default;
using T = policy::value_type;
using ctx_type = nm::material_context<policy>;
using param_type = policy::ParameterHandler;
using driver = nm::deformation_gradient_driver<policy>;
using tensor2 = driver::tensor2;
using control = nm::deformation_control<T>;
using numsim::materials::test::add;
using numsim::materials::test::constant;
using numsim::materials::test::stretch;
using numsim::materials::test::uniaxial;

constexpr T K{166.67};
constexpr T G{76.92};
constexpr T E{9 * K * G / (3 * K + G)};
constexpr T nu{(3 * K - 2 * G) / (2 * (3 * K + G))};

/// `stuck`: a constant_scalar "stuck::value" of 1, a residual that never falls.
template <typename Model>
void build(ctx_type& ctx, bool stuck = false) {
  param_type p;
  if (stuck) {
    p.insert<std::string>("name", "stuck");
    p.insert<T>("value", 1);
    ctx.create<nm::constant_scalar<policy>>(p);
    p.clear();
  }
  p.insert<std::string>("name", "F");
  ctx.create<nm::external_deformation_gradient_source<policy>>(p);
  p.clear();
  add<nm::deformation_gradient_kinematics<policy>>(ctx, "kinematics", {{"deformation_gradient_source", "F"}});
  p.insert<std::string>("name", "model");
  p.insert<std::string>("deformation_gradient_source", "F");
  if constexpr (std::is_same_v<Model, nm::neo_hooke<policy>>)
    p.insert<std::string>("kinematics_source", "kinematics");
  p.insert<T>("K", K);
  p.insert<T>("G", G);
  ctx.create<Model>(p);
  ctx.finalize();
}

param_type parameters() {
  param_type p;
  p.insert<std::string>("deformation_gradient_source", "F");
  p.insert<std::string>("stress_source", "model");
  return p;
}

TEST(DeformationControl, UniaxialStressFreesBothLateralStretches) {
  auto const I{tmech::eye<T, 3, 2>()};
  tensor2 const free{tmech::dcontract(control::uniaxial_stress().stress_projector(), I)};
  EXPECT_DOUBLE_EQ(free(0, 0), 0);
  EXPECT_DOUBLE_EQ(free(1, 1), 1);
  tensor2 g;
  g(1, 0) = 1; // the 21 component is its own slot
  EXPECT_EQ(control::uniaxial_stress().prescribed_F(g)(1, 0), 0);
  EXPECT_EQ(control::mixed({"12", "13", "22", "23", "33"}).prescribed_F(g)(1, 0), 1);
  EXPECT_DOUBLE_EQ(tensor2{tmech::dcontract(control::mixed({"21"}).stress_projector(), g)}(1, 0), 1);
  EXPECT_DOUBLE_EQ(tensor2{tmech::dcontract(control::mixed({"12"}).stress_projector(), g)}(1, 0), 0);
}

TEST(DeformationGradientDriver, PrescribedFNeedsNoIteration) {
  ctx_type ctx;
  build<nm::neo_hooke<policy>>(ctx);
  driver d(ctx, parameters());
  auto const res{d.step(stretch(1.1), tensor2{}, control::deformation(), 0, 1)};
  EXPECT_TRUE(res.converged);
  EXPECT_EQ(res.residuals.size(), 1u);
  EXPECT_GT(res.stress(0, 0), 0);
  EXPECT_DOUBLE_EQ(res.F(0, 0), 1.1);
}

TEST(DeformationGradientDriver, SaintVenantKirchhoffUniaxialStressIsExact) {
  ctx_type ctx;
  build<nm::saint_venant_kirchhoff<policy>>(ctx);
  driver d(ctx, parameters());
  T const lambda{1.05};
  auto const res{d.step(stretch(lambda), tensor2{}, control::uniaxial_stress(), 0, 1)};
  ASSERT_TRUE(res.converged);
  T const E11{(lambda * lambda - 1) / 2};
  T const E22{-nu * E11}; // S22 = 0 with S linear in E
  EXPECT_NEAR(res.F(1, 1), std::sqrt(1 + 2 * E22), 1e-12);
  EXPECT_NEAR(res.F(2, 2), std::sqrt(1 + 2 * E22), 1e-12);
  EXPECT_NEAR(res.F(0, 1), 0, 1e-14);
  // S = F^-1 P is diagonal with S11 = E * E11
  tensor2 const S{tmech::inv(res.F) * res.stress};
  EXPECT_NEAR(S(0, 0), E * E11, 1e-9);
  EXPECT_NEAR(S(1, 1), 0, 1e-9);
  EXPECT_LT(res.residuals.size(), 6u);
}

TEST(DeformationGradientDriver, NeoHookeUniaxialStressAndTangent) {
  ctx_type ctx;
  build<nm::neo_hooke<policy>>(ctx);
  driver d(ctx, parameters());
  auto const res{d.step(stretch(1.2), tensor2{}, control::uniaxial_stress(), 0, 1)};
  ASSERT_TRUE(res.converged);
  for (std::size_t a{1}; a < 9; ++a) { // every component but 11
    auto const [i, j]{nm::full_indices[a]};
    EXPECT_NEAR(res.stress(i, j), 0, 1e-8 * res.stress(0, 0)) << i << j;
  }
  EXPECT_LT(res.F(1, 1), 1);
  EXPECT_NEAR(res.F(1, 1), res.F(2, 2), 1e-12);
  EXPECT_LT(d.tangent_error(res), 1e-5);
  // Small stretch: P11 ~ E (lambda - 1)
  driver d2(ctx, parameters());
  auto const small{d2.step(stretch(1.0001), tensor2{}, control::uniaxial_stress(), 0, 1)};
  EXPECT_NEAR(small.stress(0, 0), E * 1e-4, 1e-2 * E * 1e-4);
}

// Simple shear at finite strain: a normal Cauchy stress sigma_11 = G gamma^2 appears (J = 1).
TEST(DeformationGradientDriver, SimpleShearHasANormalStress) {
  ctx_type ctx;
  build<nm::neo_hooke<policy>>(ctx);
  driver d(ctx, parameters());
  tensor2 F{tmech::eye<T, 3, 2>()};
  F(0, 1) = 0.3;
  auto const res{d.step(F, tensor2{}, control::deformation(), 0, 1)};
  EXPECT_DOUBLE_EQ(res.F(0, 1), 0.3);
  EXPECT_DOUBLE_EQ(res.F(1, 0), 0);
  tensor2 const sigma{res.stress * tmech::trans(res.F) / tmech::det(res.F)};
  EXPECT_NEAR(sigma(0, 0), G * 0.09, 1e-9);
  EXPECT_NEAR(sigma(1, 1), 0, 1e-9);
  EXPECT_NEAR(sigma(0, 1), G * 0.3, 1e-9);
  EXPECT_NEAR(sigma(0, 1), sigma(1, 0), 1e-12);
}

// The accepted F is the old value of the F source; a rejected trial leaves it.
TEST(DeformationGradientDriver, AcceptAndRejectMoveTheStartOfTheStep) {
  ctx_type ctx;
  build<nm::neo_hooke<policy>>(ctx);
  driver d(ctx, parameters());
  auto const first{d.step(stretch(1.1), tensor2{}, control::uniaxial_stress(), 0, 1)};
  EXPECT_EQ(d.accepted_F(), stretch(1.0));
  d.accept();
  EXPECT_EQ(d.accepted_F(), first.F);
  (void)d.step(stretch(3.0), tensor2{}, control::uniaxial_stress(), 1, 1);
  d.reject();
  EXPECT_EQ(d.accepted_F(), first.F);
  auto const second{d.step(stretch(1.2), tensor2{}, control::uniaxial_stress(), 1, 1)};
  EXPECT_LT(d.tangent_error(second), 1e-5);
}

// Back to F11 = 1 under uniaxial stress: P = 0 exactly, so |P| alone is no scale for the residual.
TEST(DeformationGradientDriver, UnloadingToZeroStressConverges) {
  ctx_type ctx;
  build<nm::neo_hooke<policy>>(ctx);
  driver d(ctx, parameters());
  ASSERT_TRUE(d.step(stretch(1.1), tensor2{}, control::uniaxial_stress(), 0, 1).converged);
  d.accept();
  auto const res{d.step(stretch(1.0), tensor2{}, control::uniaxial_stress(), 1, 1)};
  EXPECT_TRUE(res.converged);
  EXPECT_NEAR(tmech::norm(tensor2{res.F - stretch(1.0)}), 0, 1e-10);
}

TEST(DeformationGradientDriver, UnconvergedStepReturnsTheFItEvaluated) {
  ctx_type ctx;
  build<nm::neo_hooke<policy>>(ctx);
  auto p{parameters()};
  p.insert<int>("max_iter", 0);
  driver d(ctx, p);
  auto const res{d.step(stretch(1.1), tensor2{}, control::uniaxial_stress(), 0, 1)};
  ASSERT_FALSE(res.converged);
  d.accept();
  EXPECT_EQ(d.accepted_F(), res.F);
}

TEST(DeformationGradientDriver, InvalidSettingsAreFatal) {
  ctx_type ctx;
  build<nm::neo_hooke<policy>>(ctx);
  auto p{parameters()};
  p.insert<int>("max_iter", -1);
  EXPECT_THROW(static_cast<void>(driver{ctx, p}), u::fatal_error);
  for (auto const *key : {"tolerance", "fd_step"}) {
    auto invalid{parameters()};
    invalid.insert<T>(key, std::numeric_limits<T>::infinity());
    EXPECT_THROW(static_cast<void>(driver{ctx, invalid}), u::fatal_error);
  }
}

TEST(DeformationGradientDriver, StressAndTangentPropertiesAreParameters) {
  ctx_type ctx;
  build<nm::neo_hooke<policy>>(ctx);
  for (auto const *key : {"stress_property", "tangent_property"}) {
    auto p{parameters()};
    p.insert<std::string>(key, "no_such_property");
    EXPECT_ANY_THROW(static_cast<void>(driver{ctx, p})) << key;
  }
  auto p{parameters()};
  p.insert<std::string>("stress_property", "stress");
  p.insert<std::string>("tangent_property", "tangent");
  EXPECT_TRUE(driver(ctx, p).step(stretch(1.01), tensor2{}, control::deformation(), 0, 1).converged);
}

TEST(DeformationGradientDriver, PassesTheResidualSettingsToThePoint) {
  ctx_type ctx;
  build<nm::neo_hooke<policy>>(ctx, true);
  auto p{parameters()};
  p.insert<std::string>("residual_source", "stuck::value");
  p.insert<int>("max_passes", 3);
  driver stuck{ctx, p};
  EXPECT_THROW(static_cast<void>(stuck.step(stretch(1.01), tensor2{}, control::deformation(), 0, 1)), u::cutback_error);
  p.insert<T>("residual_tolerance", 2);
  driver loose{ctx, p};
  EXPECT_TRUE(loose.step(stretch(1.01), tensor2{}, control::deformation(), 0, 1).converged);
}

TEST(DeformationControl, ARepeatedComponentIsAnError) {
  EXPECT_THROW(static_cast<void>(control::mixed({"21", "21"})), std::invalid_argument);
  EXPECT_NO_THROW(static_cast<void>(control::mixed({"12", "21"}))) << "two slots";
}

// Zero moduli: zero stress and tangent, an error of zero rather than 0 / 0.
TEST(DeformationGradientDriver, TangentErrorOfAZeroTangentIsFinite) {
  ctx_type ctx;
  add<nm::external_deformation_gradient_source<policy>>(ctx, "F");
  add<nm::saint_venant_kirchhoff<policy>>(ctx, "model", {{"deformation_gradient_source", "F"}, {"K", 0.0}, {"G", 0.0}});
  ctx.finalize();
  driver d(ctx, parameters());
  auto const res{d.step(stretch(1.1), tensor2{}, control::deformation(), 0, 1)};
  EXPECT_EQ(d.tangent_error(res), 0);
}

// uniaxial_stress() prescribes F21 = F31 = F32 = 0: a rotation left by an earlier shear is taken out, and the
// rotations that cost no stress at P = 0 are no unknowns. For an isotropic material F is diagonal.
TEST(DeformationGradientDriver, UniaxialStressGivesAnUpperTriangularF) {
  for (auto const &[i, j] : {std::pair{0, 1}, std::pair{1, 0}, std::pair{1, 2}, std::pair{2, 1}}) {
    ctx_type ctx;
    build<nm::neo_hooke<policy>>(ctx);
    driver d(ctx, parameters());
    tensor2 sheared{stretch(1.0)};
    sheared(i, j) = 1e-3;
    ASSERT_TRUE(d.step(sheared, tensor2{}, control::deformation(), 0, 1).converged);
    d.accept();
    auto const res{d.step(stretch(1.0 + 1e-6), tensor2{}, control::uniaxial_stress(), 1, 1)};
    ASSERT_TRUE(res.converged) << i << j;
    EXPECT_EQ(res.F(1, 0), 0) << i << j;
    EXPECT_EQ(res.F(2, 0), 0) << i << j;
    EXPECT_EQ(res.F(2, 1), 0) << i << j;
    EXPECT_NEAR(res.F(i, j), 0, 1e-15) << i << j;
    EXPECT_NEAR(res.F(1, 1) - 1, -nu * 1e-6, 1e-3 * nu * 1e-6) << i << j;
    EXPECT_LE(res.residuals.size(), 4u) << i << j;
  }
}

/// Saint Venant-Kirchhoff with a Mori-Tanaka stiffness of fibres tilted out of the axes: Green-Lagrange strain,
/// S = C : E, P = F S.
void build_anisotropic(ctx_type &ctx) {
  add<nm::external_deformation_gradient_source<policy>>(ctx, "F");
  add<nm::seth_hill_strain<policy>>(ctx, "strain", {{"m", 2.0}, {"deformation_gradient_source", "F"}});
  for (auto const &[name, scale] : {std::pair{"matrix", 1.0}, std::pair{"fibre", 20.0}}) {
    constant(ctx, std::string{name} + "_K", scale * K);
    constant(ctx, std::string{name} + "_G", scale * G);
    add<nm::isotropic_tangent<policy>>(ctx, std::string{name} + "_C",
        {{"K_source", std::string{name} + "_K"}, {"G_source", std::string{name} + "_G"}});
  }
  add<nm::isotropic_moduli<policy>>(ctx, "moduli", {{"tangent_source", "matrix_C"}});
  add<nm::eshelby_spheroid<policy>>(ctx, "shape",
      {{"nu_source", "moduli"}, {"nu_property", "poisson_ratio"}, {"aspect_ratio", 10.0},
       {"direction", std::vector<T>{std::sqrt(3.0) / 2, 0.5, 0.3}}});
  constant(ctx, "c", 0.2);
  constant(ctx, "cm", 0.8);
  add<nm::phase<policy>>(ctx, "fibres", {{"tangent_source", "fibre_C"}, {"eshelby_source", "shape"}, {"fraction_source", "c"}});
  add<nm::phase<policy>>(ctx, "matrix", {{"tangent_source", "matrix_C"}, {"fraction_source", "cm"}});
  add<nm::mean_field_composite_global<policy>>(ctx, "composite",
      {{"phases", std::vector<std::string>{"matrix", "fibres"}},
       {"kernel", nm::object_spec<param_type>{"mori_tanaka", {}}}});
  add<nm::linear_stress<policy>>(ctx, "S", {{"tangent_source", "composite"}, {"strain_source", "strain"}});
  add<nm::lagrangian_stress_to_first_piola<policy>>(ctx, "model",
      {{"stress_source", "S"}, {"tangent_source", "composite"}, {"strain_source", "strain"},
       {"deformation_gradient_source", "F"}});
  ctx.finalize();
}

// With the shear parts of F free, P = J sigma F^-T is uniaxial only if F^-1 e1 is parallel to e1: the gauge.
TEST(DeformationGradientDriver, UniaxialStressIsUniaxialForAnAnisotropicMaterial) {
  ctx_type ctx;
  build_anisotropic(ctx);
  driver d(ctx, parameters());
  auto const res{d.step(stretch(1.05), tensor2{}, control::uniaxial_stress(), 0, 1)};
  ASSERT_TRUE(res.converged);
  tensor2 const sigma{res.stress * tmech::trans(res.F) / tmech::det(res.F)};
  EXPECT_GT(tmech::norm(tensor2{res.F - tmech::trans(res.F)}), 1e-3) << "shear in F";
  EXPECT_LE(tmech::norm(tensor2{sigma - uniaxial(sigma(0, 0))}), 1e-10 * sigma(0, 0));
  EXPECT_LE(tmech::norm(tensor2{res.stress - uniaxial(res.stress(0, 0))}), 1e-10 * res.stress(0, 0));
  EXPECT_LT(d.tangent_error(res), 1e-5);
}

// Near F = I the stress is a difference of O(1) terms: it converges to its roundoff, not to tolerance * |P|.
TEST(DeformationGradientDriver, TinyStretchesConverge) {
  ctx_type ctx;
  build<nm::neo_hooke<policy>>(ctx);
  driver d(ctx, parameters());
  for (T const e : {1e-6, 1e-8, 1e-10, -1e-8}) {
    auto const res{d.step(stretch(1 + e), tensor2{}, control::uniaxial_stress(), 0, 1)};
    ASSERT_TRUE(res.converged) << e;
    EXPECT_NEAR(res.F(1, 1) - 1, -nu * e, 1e-3 * nu * std::abs(e)) << e;
    EXPECT_NEAR(res.stress(0, 0), E * e, 1e-3 * E * std::abs(e)) << e;
    EXPECT_LE(res.residuals.size(), 4u) << e;
  }
}

/// F -> Green-Lagrange strain -> J2 plasticity on it -> P: a history material at finite strain.
/// `solver_iterations` 0: every plastic step throws.
void build_plastic(ctx_type &ctx, int solver_iterations = 50) {
  add<nm::external_deformation_gradient_source<policy>>(ctx, "F");
  add<nm::seth_hill_strain<policy>>(ctx, "strain", {{"m", 2.0}, {"deformation_gradient_source", "F"}});
  add<nm::local_newton<policy>>(ctx, "solver", {{"max_iter", solver_iterations}});
  add<nm::linear_isotropic_hardening<policy>>(ctx, "hardening", {{"source", "j2"}, {"K", 1000.0}});
  add<nm::j2_plasticity<policy>>(ctx, "j2",
      {{"K", K}, {"G", G}, {"sigma_0", 0.5}, {"hardening_source", "hardening"}, {"strain_source", "strain"},
       {"solver_source", "solver"}});
  add<nm::lagrangian_stress_to_first_piola<policy>>(ctx, "model",
      {{"stress_source", "j2"}, {"tangent_source", "j2"}, {"strain_source", "strain"},
       {"deformation_gradient_source", "F"}});
  ctx.finalize();
}

// The check perturbs F around a plastic trial with accepted plastic strain: the algorithmic tangent matches.
TEST(DeformationGradientDriver, TangentErrorOfAHistoryMaterial) {
  ctx_type ctx;
  build_plastic(ctx);
  driver d(ctx, parameters());
  ASSERT_TRUE(d.step(stretch(1.005), tensor2{}, control::uniaxial_stress(), 0, 1).converged);
  d.accept();
  auto const &plastic{d.point().history<tensor2>("j2", "plastic_strain")};
  EXPECT_GT(tmech::norm(plastic.old_value()), 0) << "accepted plastic strain";
  tensor2 F{stretch(1.01, 0.997, 0.997)};
  F(0, 1) = 0.02;
  auto const res{d.step(F, tensor2{}, control::deformation(), 1, 1)};
  ASSERT_TRUE(res.converged);
  EXPECT_GT(tmech::norm(tensor2{plastic.new_value() - plastic.old_value()}), 0) << "a plastic step";
  EXPECT_LT(d.tangent_error(res), 1e-5);
}

// After a throw the point stays failed: accept() throws until reject().
TEST(DeformationGradientDriver, AcceptAfterAFailedStepThrows) {
  ctx_type ctx;
  build_plastic(ctx, 0);
  driver d(ctx, parameters());
  EXPECT_THROW(static_cast<void>(d.step(stretch(1.01), tensor2{}, control::uniaxial_stress(), 0, 1)),
               u::cutback_error);
  EXPECT_ANY_THROW(d.accept());
  d.reject();
  EXPECT_EQ(d.accepted_F(), stretch(1.0));
  ASSERT_TRUE(d.step(stretch(1.001), tensor2{}, control::uniaxial_stress(), 0, 1).converged);
  d.accept();
}

// Just below yield, the +fd_step perturbation of the check yields and the return map throws: the converged trial is
// evaluated again, so accept() commits it.
TEST(DeformationGradientDriver, AThrowInTheTangentCheckKeepsTheTrial) {
  ctx_type ctx;
  build_plastic(ctx, 0);
  auto p{parameters()};
  p.insert<T>("fd_step", 1e-4);
  driver d(ctx, p);
  T const yield{0.5 / (2 * G)}; // uniaxial Green-Lagrange strain
  auto const res{d.step(stretch(std::sqrt(1 + 2 * 0.98 * yield)), tensor2{}, control::deformation(), 0, 1)};
  ASSERT_TRUE(res.converged);
  EXPECT_THROW(static_cast<void>(d.tangent_error(res)), u::cutback_error);
  d.accept();
  EXPECT_EQ(d.accepted_F(), res.F);
}

} // namespace

