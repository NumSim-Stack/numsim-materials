#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <tmech/tmech.h>
#include "numsim-materials/core/material_context.h"
#include "numsim-materials/materials/constant_scalar.h"
#include "numsim-materials/materials/elastic_strain.h"
#include "numsim-materials/materials/linear_elasticity.h"
#include "numsim-materials/materials/linear_isotropic_hardening.h"
#include "numsim-materials/materials/exponential_isotropic_hardening.h"
#include "numsim-materials/materials/j2_plasticity.h"
#include "numsim-materials/materials/thermal_eigenstrain.h"
#include "numsim-materials/materials/weighted_sum.h"
#include "numsim-materials/solvers/local_newton.h"
#include "numsim-materials/driver/external_state_source.h"
#include "numsim-materials/driver/material_point_driver.h"
#include "test_support.h"

namespace {

namespace nm = numsim::materials;
namespace u = numsim::materials::umat;

using policy = nm::material_policy_default;
using T = policy::value_type;
using ctx_type = nm::material_context<policy>;
using param_type = policy::ParameterHandler;
using driver = nm::material_point_driver<policy>;
using tensor2 = driver::tensor2;
using tensor4 = driver::tensor4;
using control = nm::load_control<T>;
using numsim::materials::test::add;

constexpr T K{166.67};
constexpr T G{76.92};
constexpr T E{9 * K * G / (3 * K + G)};
constexpr T nu{(3 * K - 2 * G) / (2 * (3 * K + G))};
constexpr T sigma_0{0.5}; // yields at about 2.5e-3
constexpr T H{1000.0};
constexpr T alpha{1e-4};

tensor2 axial(T value) {
  tensor2 v;
  v(0, 0) = value;
  return v;
}

/// `stuck`: a constant_scalar "stuck::value" of 1, a residual that never falls.
void build_elastic(ctx_type& ctx, bool stuck = false) {
  param_type p;
  if (stuck) {
    p.insert<std::string>("name", "stuck");
    p.insert<T>("value", 1);
    ctx.create<nm::constant_scalar<policy>>(p);
    p.clear();
  }
  p.insert<std::string>("name", "strain");
  ctx.create<nm::external_strain_source<policy>>(p);
  p.clear();
  add<nm::linear_elasticity<policy>>(ctx, "elastic", {{"strain_producer_name", "strain"}, {"K", K}, {"G", G}});
  ctx.finalize();
}

/// `solver_iterations` 0: every plastic step throws.
void build_j2(ctx_type& ctx, bool exponential = false, int solver_iterations = 50) {
  param_type p;
  add<nm::external_strain_source<policy>>(ctx, "strain");
  add<nm::local_newton<policy>>(ctx, "solver", {{"max_iter", solver_iterations}});
  p.insert<std::string>("name", "hardening");
  p.insert<std::string>("source", "j2");
  if (exponential) {
    p.insert<T>("K_inf", 1.0);
    p.insert<T>("delta", 200.0);
    ctx.create<nm::exponential_isotropic_hardening<policy>>(p);
  } else {
    p.insert<T>("K", H);
    ctx.create<nm::linear_isotropic_hardening<policy>>(p);
  }
  p.clear();
  add<nm::j2_plasticity<policy>>(ctx, "j2",
      {{"K", K}, {"G", G}, {"sigma_0", sigma_0}, {"hardening_source", "hardening"}, {"strain_source", "strain"},
       {"solver_source", "solver"}});
  ctx.finalize();
}

/// "elastic" and copies with scaled moduli, all on "strain": "stiff" 5/4, "double" 2, "half" 1/2, "void" 0.
void build_scaled(ctx_type& ctx) {
  add<nm::external_strain_source<policy>>(ctx, "strain");
  for (auto const &[name, scale] : {std::pair{"elastic", 1.0}, std::pair{"stiff", 1.25}, std::pair{"double", 2.0},
                                    std::pair{"half", 0.5}, std::pair{"void", 0.0}})
    add<nm::linear_elasticity<policy>>(ctx, name, {{"strain_producer_name", "strain"}, {"K", scale * K}, {"G", scale * G}});
  ctx.finalize();
}

/// "sum": a prestress (elastic on the fixed strain "pre", its tangent left out) plus "soft" on "strain" with `scale`
/// times the moduli. A large stress with a correct, small tangent.
void build_prestressed(ctx_type& ctx, T scale) {
  add<nm::external_strain_source<policy>>(ctx, "strain");
  auto &pre{add<nm::external_strain_source<policy>>(ctx, "pre")};
  add<nm::linear_elasticity<policy>>(ctx, "prestress", {{"strain_producer_name", "pre"}, {"K", K}, {"G", G}});
  add<nm::linear_elasticity<policy>>(ctx, "soft", {{"strain_producer_name", "strain"}, {"K", scale * K}, {"G", scale * G}});
  add<nm::linear_elasticity<policy>>(ctx, "void", {{"strain_producer_name", "strain"}, {"K", 0.0}, {"G", 0.0}});
  numsim::materials::test::constant(ctx, "one", 1.0);
  using terms_type = std::vector<std::pair<std::string, std::string>>;
  add<nm::weighted_sum<policy>>(ctx, "sum", {{"terms", terms_type{{"one", "prestress"}, {"one", "soft"}}},
                                             {"tangent_sources", std::vector<std::string>{"void", ""}}});
  ctx.finalize();
  tensor2 const eps{axial(1e-3)};
  pre.bind(eps, eps);
}

/// "strain" -> "elastic_strain" (less the thermal eigenstrain of the scalar source "clock") -> "elastic".
void build_thermal(ctx_type& ctx) {
  add<nm::external_strain_source<policy>>(ctx, "strain");
  add<nm::external_scalar_source<policy>>(ctx, "clock");
  numsim::materials::test::constant(ctx, "alpha", alpha);
  add<nm::thermal_eigenstrain<policy>>(ctx, "thermal", {{"alpha_source", "alpha::value"}, {"temperature_source", "clock"}});
  add<nm::elastic_strain<policy>>(ctx, "elastic_strain",
      {{"strain_source", "strain"}, {"eigenstrain_sources", std::vector<std::string>{"thermal"}}});
  add<nm::linear_elasticity<policy>>(ctx, "elastic", {{"strain_producer_name", "elastic_strain"}, {"K", K}, {"G", G}});
  ctx.finalize();
}

param_type parameters_for(std::string const &stress_source) {
  param_type p;
  p.insert<std::string>("strain_source", "strain");
  p.insert<std::string>("stress_source", stress_source);
  return p;
}

TEST(MaterialPointDriver, StrainControlNeedsNoIteration) {
  ctx_type ctx;
  build_elastic(ctx);
  driver d(ctx, parameters_for("elastic"));
  auto const res{d.step(axial(1e-3), tensor2{}, control::strain(), 0, 1)};
  EXPECT_TRUE(res.converged);
  EXPECT_EQ(res.residuals.size(), 1u);
  EXPECT_NEAR(res.stress(0, 0), (K + 4 * G / 3) * 1e-3, 1e-12);
  EXPECT_NEAR(res.stress(1, 1), (K - 2 * G / 3) * 1e-3, 1e-12);
}

TEST(MaterialPointDriver, UniaxialStressOfLinearElasticityConvergesInOneCorrection) {
  ctx_type ctx;
  build_elastic(ctx);
  driver d(ctx, parameters_for("elastic"));
  auto const res{d.step(axial(1e-3), tensor2{}, control::uniaxial_stress(), 0, 1)};
  ASSERT_TRUE(res.converged);
  EXPECT_EQ(res.residuals.size(), 2u);
  EXPECT_NEAR(res.stress(0, 0), E * 1e-3, 1e-10);
  EXPECT_NEAR(res.strain(1, 1), -nu * 1e-3, 1e-14);
  EXPECT_NEAR(res.strain(2, 2), -nu * 1e-3, 1e-14);
  EXPECT_NEAR(tmech::norm(tensor2{res.stress - axial(res.stress(0, 0))}), 0, 1e-10);
}

TEST(MaterialPointDriver, UniaxialStressOfJ2FollowsTheBilinearCurve) {
  ctx_type ctx;
  build_j2(ctx);
  driver d(ctx, parameters_for("j2"));
  driver::step_result res;
  for (int n{1}; n <= 20; ++n) {
    res = d.step(axial(n * 5e-4), tensor2{}, control::uniaxial_stress(), 0, 1);
    ASSERT_TRUE(res.converged) << n;
    d.accept();
  }
  T const eps{20 * 5e-4};
  EXPECT_NEAR(res.stress(0, 0), (eps + sigma_0 / H) / (1 / E + 1 / H), 1e-8);
  EXPECT_NEAR(tmech::norm(tensor2{res.stress - axial(res.stress(0, 0))}), 0, 1e-8);
  EXPECT_LE(res.residuals.size(), 6u);
}

// Linear hardening is linear once yielded; exponential hardening is not.
TEST(MaterialPointDriver, J2UniaxialStressConvergesQuadratically) {
  ctx_type ctx;
  build_j2(ctx, true);
  driver d(ctx, parameters_for("j2"));
  auto const res{d.step(axial(5e-3), tensor2{}, control::uniaxial_stress(), 0, 1)};
  ASSERT_TRUE(res.converged);
  ASSERT_GE(res.residuals.size(), 3u);
  for (std::size_t k{2}; k + 1 < res.residuals.size(); ++k)
    EXPECT_LT(res.residuals[k], 10 * res.residuals[k - 1] * res.residuals[k - 1] / res.residuals[0]) << k;
}

TEST(MaterialPointDriver, ElasticUnloadingAfterYieldHasSlopeE) {
  ctx_type ctx;
  build_j2(ctx);
  driver d(ctx, parameters_for("j2"));
  auto const loaded{d.step(axial(5e-3), tensor2{}, control::uniaxial_stress(), 0, 1)};
  d.accept();
  auto const unloaded{d.step(axial(4e-3), tensor2{}, control::uniaxial_stress(), 1, 1)};
  EXPECT_NEAR(loaded.stress(0, 0) - unloaded.stress(0, 0), E * 1e-3, 1e-8);
}

TEST(MaterialPointDriver, ReportsTheTangentErrorAgainstFiniteDifferences) {
  ctx_type ctx;
  build_j2(ctx);
  driver d(ctx, parameters_for("j2"));
  auto const res{d.step(axial(5e-3), tensor2{}, control::uniaxial_stress(), 0, 1)};
  EXPECT_LT(d.tangent_error(res), 1e-5);
}

// Shear stress control: gamma_12 prescribed, everything else stress free.
TEST(MaterialPointDriver, ShearSlotUnderStressControlGivesPureShear) {
  ctx_type ctx;
  build_elastic(ctx);
  driver d(ctx, parameters_for("elastic"));
  tensor2 eps;
  eps(0, 1) = eps(1, 0) = 1e-3;
  auto const res{d.step(eps, tensor2{}, control::mixed({"11", "22", "33", "13", "23"}), 0, 1)};
  ASSERT_TRUE(res.converged);
  EXPECT_NEAR(res.stress(0, 1), 2 * G * 1e-3, 1e-10);
  EXPECT_NEAR(tmech::norm(tensor2{res.strain - eps}), 0, 1e-14);
}

// The check perturbs the trial and evaluates it again: accepting afterwards is the same as without the check.
TEST(MaterialPointDriver, TheTangentCheckLeavesTheTrialAsItWas) {
  ctx_type checked_ctx, plain_ctx;
  build_j2(checked_ctx, true);
  build_j2(plain_ctx, true);
  driver checked(checked_ctx, parameters_for("j2")), plain(plain_ctx, parameters_for("j2"));
  for (auto *d : {&checked, &plain}) {
    auto const res{d->step(axial(4e-3), tensor2{}, control::uniaxial_stress(), 0, 1)};
    if (d == &checked) {
      EXPECT_LT(d->tangent_error(res), 1e-5);
    }
    d->accept();
  }
  auto const a{checked.step(axial(8e-3), tensor2{}, control::uniaxial_stress(), 1, 1)};
  auto const b{plain.step(axial(8e-3), tensor2{}, control::uniaxial_stress(), 1, 1)};
  EXPECT_EQ(a.stress, b.stress);
  EXPECT_EQ(checked_ctx.get<tensor2>("j2", "plastic_strain"), plain_ctx.get<tensor2>("j2", "plastic_strain"));
}

// The accepted strain is the old value of the strain source: the next step starts there.
TEST(MaterialPointDriver, AcceptMakesTheStepTheStartOfTheNext) {
  ctx_type ctx;
  build_j2(ctx);
  driver d(ctx, parameters_for("j2"));
  auto const res{d.step(axial(5e-3), tensor2{}, control::uniaxial_stress(), 0, 1)};
  EXPECT_EQ(d.accepted_strain(), tensor2{}) << "not accepted yet";
  d.accept();
  EXPECT_EQ(d.accepted_strain(), res.strain);
}

// A rejected step leaves the history as it was accepted: the run continues as if it had not been tried.
TEST(MaterialPointDriver, RejectReturnsToTheAcceptedState) {
  ctx_type reference_ctx, rejecting_ctx;
  build_j2(reference_ctx);
  build_j2(rejecting_ctx);
  driver reference(reference_ctx, parameters_for("j2")), rejecting(rejecting_ctx, parameters_for("j2"));
  for (auto *d : {&reference, &rejecting}) {
    (void)d->step(axial(4e-3), tensor2{}, control::uniaxial_stress(), 0, 1);
    d->accept();
  }
  (void)rejecting.step(axial(4e-2), tensor2{}, control::uniaxial_stress(), 1, 1);
  rejecting.reject();
  auto const a{rejecting.step(axial(6e-3), tensor2{}, control::uniaxial_stress(), 1, 1)};
  auto const b{reference.step(axial(6e-3), tensor2{}, control::uniaxial_stress(), 1, 1)};
  EXPECT_EQ(a.stress, b.stress);
  EXPECT_EQ(a.strain, b.strain);
}

// Central differences: a coarser step gives a larger error on a nonlinear path.
TEST(MaterialPointDriver, FiniteDifferenceStepIsAParameter) {
  ctx_type ctx;
  build_j2(ctx, true);
  auto coarse_parameters{parameters_for("j2")};
  coarse_parameters.insert<T>("fd_step", 1e-3);
  driver fine(ctx, parameters_for("j2")), coarse(ctx, coarse_parameters);
  auto const res{fine.step(axial(5e-3), tensor2{}, control::uniaxial_stress(), 0, 1)};
  EXPECT_GT(coarse.tangent_error(res), 10 * fine.tangent_error(res));
}

// Out of iterations: the result is the last evaluated trial, the one accept() commits.
TEST(MaterialPointDriver, UnconvergedStepReturnsTheStrainItEvaluated) {
  ctx_type ctx;
  build_elastic(ctx);
  auto parameters{parameters_for("elastic")};
  parameters.insert<int>("max_iter", 0);
  driver d(ctx, parameters);
  auto const res{d.step(axial(1e-3), tensor2{}, control::uniaxial_stress(), 0, 1)};
  ASSERT_FALSE(res.converged);
  EXPECT_EQ(res.residuals.size(), 1u);
  EXPECT_EQ(res.stress, d.point().output<tensor2>("elastic", "stress"));
  d.accept();
  EXPECT_EQ(d.accepted_strain(), res.strain);
}

TEST(MaterialPointDriver, InvalidSettingsAreFatal) {
  ctx_type ctx;
  build_elastic(ctx);
  auto with = [](auto set) {
    auto p{parameters_for("elastic")};
    set(p);
    return p;
  };
  EXPECT_THROW(static_cast<void>(driver{ctx, with([](auto &p) { p.template insert<int>("max_iter", -1); })}),
               u::fatal_error);
  EXPECT_THROW(static_cast<void>(driver{ctx, with([](auto &p) { p.template insert<T>("fd_step", 0); })}),
               u::fatal_error);
  EXPECT_THROW(static_cast<void>(driver{ctx, with([](auto &p) { p.template insert<T>("tolerance", -1); })}),
               u::fatal_error);
  for (auto const *key : {"tolerance", "fd_step"}) {
    auto invalid{parameters_for("elastic")};
    invalid.insert<T>(key, std::numeric_limits<T>::infinity());
    EXPECT_THROW(static_cast<void>(driver{ctx, invalid}), u::fatal_error);
  }
}

TEST(MaterialPointDriver, ParametersAreChecked) {
  ctx_type ctx;
  build_elastic(ctx);
  param_type missing;
  missing.insert<std::string>("stress_source", "elastic");
  EXPECT_ANY_THROW(static_cast<void>(driver{ctx, missing})) << "strain_source is required";
  param_type wrong;
  wrong.insert<std::string>("strain_source", "elastic");
  wrong.insert<std::string>("stress_source", "elastic");
  EXPECT_THROW(static_cast<void>(driver{ctx, wrong}), u::fatal_error) << "not a strain source";
}

TEST(MaterialPointDriver, StressAndTangentPropertiesAreParameters) {
  ctx_type ctx;
  build_j2(ctx);
  auto p{parameters_for("j2")};
  p.insert<std::string>("stress_property", "plastic_strain");
  driver d{ctx, p};
  auto const res{d.step(axial(1e-2), tensor2{}, control::strain(), 0, 1)};
  EXPECT_EQ(res.stress, d.point().output<tensor2>("j2", "plastic_strain")) << "the step reads the named property";
  EXPECT_GT(tmech::norm(res.stress), 0) << "past yield";
  auto missing{parameters_for("j2")};
  missing.insert<std::string>("tangent_property", "no_such_tangent");
  EXPECT_ANY_THROW(static_cast<void>(driver{ctx, missing}));
}

TEST(MaterialPointDriver, PassesTheResidualSettingsToThePoint) {
  ctx_type ctx;
  build_elastic(ctx, true);
  auto p{parameters_for("elastic")};
  p.insert<std::string>("residual_source", "stuck::value");
  p.insert<int>("max_passes", 3);
  driver stuck{ctx, p};
  EXPECT_THROW(static_cast<void>(stuck.step(axial(1e-3), tensor2{}, control::strain(), 0, 1)), u::cutback_error);
  p.insert<T>("residual_tolerance", 2);
  driver loose{ctx, p};
  EXPECT_TRUE(loose.step(axial(1e-3), tensor2{}, control::strain(), 0, 1).converged);
}

// Two entries for one slot would add its projector twice.
TEST(LoadControl, ARepeatedComponentIsAnError) {
  EXPECT_THROW(static_cast<void>(control::mixed({"22", "22"})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(control::mixed({"12", "33", "12"})), std::invalid_argument);
  EXPECT_NO_THROW(static_cast<void>(control::mixed({"11", "22", "33", "12", "13", "23"})));
}

// A fully damaged point: zero tangent and zero stress, so the error is zero, not 0 / 0.
TEST(MaterialPointDriver, TangentErrorOfAZeroTangentIsFinite) {
  ctx_type ctx;
  build_scaled(ctx);
  driver none(ctx, parameters_for("void"));
  auto const res{none.step(axial(1e-3), tensor2{}, control::strain(), 0, 1)};
  EXPECT_EQ(none.tangent_error(res), 0);
  auto bad{parameters_for("void")};
  bad.insert<std::string>("tangent_source", "elastic");
  driver spurious(ctx, bad);
  auto const flat{spurious.step(axial(1e-3), tensor2{}, control::strain(), 0, 1)};
  EXPECT_DOUBLE_EQ(spurious.tangent_error(flat), tmech::norm(flat.tangent));

  auto p{parameters_for("elastic")};
  p.insert<std::string>("tangent_source", "void");
  driver missing(ctx, p);
  auto const wrong{missing.step(axial(1e-3), tensor2{}, control::strain(), 0, 1)};
  EXPECT_NEAR(missing.tangent_error(wrong), 1, 1e-6) << "relative to the finite-difference tangent";
}

// Relative to the finite-difference tangent, the reference: twice the moduli is an error of 1, half of 1/2.
TEST(MaterialPointDriver, TangentErrorIsRelativeToTheFiniteDifferences) {
  ctx_type ctx;
  build_scaled(ctx);
  for (auto const &[source, error] : {std::pair{"double", 1.0}, std::pair{"half", 0.5}}) {
    auto p{parameters_for("elastic")};
    p.insert<std::string>("tangent_source", source);
    driver d(ctx, p);
    auto const res{d.step(axial(1e-3), tensor2{}, control::strain(), 0, 1)};
    EXPECT_NEAR(d.tangent_error(res), error, 1e-6) << source;
  }
}

// Moduli far below the resolution eps |sigma| / fd_step of the differences: the differences are roundoff, a
// correct tangent is no error (relative to the larger of the two it was about 1).
TEST(MaterialPointDriver, TangentErrorOfATangentBelowTheRoundoffIsSmall) {
  ctx_type ctx;
  build_prestressed(ctx, 1e-14);
  driver d(ctx, parameters_for("sum"));
  auto const res{d.step(axial(1e-3), tensor2{}, control::strain(), 0, 1)};
  EXPECT_GT(tmech::norm(res.stress), 0.1);
  EXPECT_LT(tmech::norm(res.tangent), 1e-10);
  EXPECT_LT(d.tangent_error(res), 0.2);
}

// The Newton matrix from "stiff", the stress from "elastic": converges, linearly, to the stress of "elastic".
TEST(MaterialPointDriver, TheTangentCanComeFromAnotherSource) {
  ctx_type ctx;
  build_scaled(ctx);
  auto p{parameters_for("elastic")};
  p.insert<std::string>("tangent_source", "stiff");
  driver d(ctx, p);
  auto const res{d.step(axial(1e-3), tensor2{}, control::uniaxial_stress(), 0, 1)};
  ASSERT_TRUE(res.converged);
  EXPECT_EQ(res.tangent, (d.point().output<tensor4>("stiff", "tangent")));
  EXPECT_GT(res.residuals.size(), 3u);
  EXPECT_NEAR(res.stress(0, 0), E * 1e-3, 1e-10);
  EXPECT_NEAR(res.strain(1, 1), -nu * 1e-3, 1e-12);
  EXPECT_NEAR(d.tangent_error(res), 0.25, 1e-6) << "|5/4 C - C| / |C|";
}

// After a throw the point stays failed: accept() throws until reject().
TEST(MaterialPointDriver, AcceptAfterAFailedStepThrows) {
  ctx_type ctx;
  build_j2(ctx, false, 0);
  driver d(ctx, parameters_for("j2"));
  EXPECT_THROW(static_cast<void>(d.step(axial(1e-2), tensor2{}, control::uniaxial_stress(), 0, 1)), u::cutback_error);
  EXPECT_ANY_THROW(d.accept());
  d.reject();
  EXPECT_EQ(d.accepted_strain(), tensor2{});
}

// The local return map fails on every plastic step (max_iter 0): throw, reject(), and the run goes on unchanged.
TEST(MaterialPointDriver, ThrowRejectStepRecovers) {
  ctx_type reference_ctx, failing_ctx;
  build_j2(reference_ctx, true);
  build_j2(failing_ctx, true, 0);
  driver reference(reference_ctx, parameters_for("j2")), failing(failing_ctx, parameters_for("j2"));
  for (auto *d : {&reference, &failing}) {
    ASSERT_TRUE(d->step(axial(1e-3), tensor2{}, control::uniaxial_stress(), 0, 1).converged);
    d->accept();
  }
  EXPECT_THROW(static_cast<void>(failing.step(axial(1e-2), tensor2{}, control::uniaxial_stress(), 1, 1)),
               u::cutback_error);
  failing.reject();
  auto const a{failing.step(axial(2e-3), tensor2{}, control::uniaxial_stress(), 1, 1)};
  auto const b{reference.step(axial(2e-3), tensor2{}, control::uniaxial_stress(), 1, 1)};
  ASSERT_TRUE(a.converged);
  EXPECT_EQ(a.stress, b.stress);
  EXPECT_EQ(a.strain, b.strain);
  failing.accept();
  EXPECT_EQ(failing.accepted_strain(), a.strain);
}

// Just below yield, the +fd_step perturbation of the check yields and the return map throws: the converged trial is
// evaluated again, so accept() commits it and the next step starts from it.
TEST(MaterialPointDriver, AThrowInTheTangentCheckKeepsTheTrial) {
  ctx_type ctx;
  build_j2(ctx, true, 0);
  auto p{parameters_for("j2")};
  p.insert<T>("fd_step", 1e-4);
  driver d(ctx, p);
  T const yield{sigma_0 / (2 * G)}; // uniaxial strain
  auto const res{d.step(axial(0.98 * yield), tensor2{}, control::strain(), 0, 1)};
  ASSERT_TRUE(res.converged);
  EXPECT_THROW(static_cast<void>(d.tangent_error(res)), u::cutback_error);
  d.accept();
  EXPECT_EQ(d.accepted_strain(), res.strain);
  ASSERT_TRUE(d.step(axial(0.5 * yield), tensor2{}, control::strain(), 1, 1).converged);
  d.accept();
  EXPECT_EQ(d.accepted_strain(), axial(0.5 * yield));
}

// Two drivers on one context share its history: accept() of one moves the start of the other.
TEST(MaterialPointDriver, DriversOnOneContextShareTheHistory) {
  ctx_type ctx;
  build_j2(ctx);
  driver a(ctx, parameters_for("j2")), b(ctx, parameters_for("j2"));
  auto const res{a.step(axial(5e-3), tensor2{}, control::uniaxial_stress(), 0, 1)};
  a.accept();
  EXPECT_EQ(b.accepted_strain(), res.strain);
}

// time_source: the driver binds (time, time + dt); the eigenstrain reads the new value.
TEST(MaterialPointDriver, TheTimeSourceIsBoundToTheStep) {
  ctx_type ctx;
  build_thermal(ctx);
  auto p{parameters_for("elastic")};
  p.insert<std::string>("time_source", "clock");
  driver d(ctx, p);
  auto const res{d.step(tensor2{}, tensor2{}, control::strain(), 2, 0.5)};
  auto const &clock{d.point().history<T>("clock", "state")};
  EXPECT_EQ(clock.old_value(), 2);
  EXPECT_EQ(clock.new_value(), 2.5);
  EXPECT_NEAR(res.stress(0, 0), -3 * K * alpha * 2.5, 1e-12);
  EXPECT_NEAR(res.stress(0, 1), 0, 1e-14);
}

// Without time_source the clock is no input of the point and stays where it is.
TEST(MaterialPointDriver, WithoutATimeSourceTheClockIsNotBound) {
  ctx_type ctx;
  build_thermal(ctx);
  driver d(ctx, parameters_for("elastic"));
  auto const res{d.step(tensor2{}, tensor2{}, control::strain(), 2, 0.5)};
  EXPECT_EQ(d.point().history<T>("clock", "state").new_value(), 0);
  EXPECT_EQ(res.stress, tensor2{});
  EXPECT_THROW(static_cast<void>(d.point().input<nm::external_scalar_source<policy>>("clock")), u::fatal_error);
}

// All six components stress controlled, with a shear target: one correction to sigma*.
TEST(MaterialPointDriver, FullStressControlReachesAShearTarget) {
  ctx_type ctx;
  build_elastic(ctx);
  driver d(ctx, parameters_for("elastic"));
  tensor2 target{axial(0.2)};
  target(0, 1) = target(1, 0) = 0.1;
  auto const res{d.step(tensor2{}, target, control::mixed({"11", "22", "33", "12", "13", "23"}), 0, 1)};
  ASSERT_TRUE(res.converged);
  EXPECT_EQ(res.residuals.size(), 2u);
  EXPECT_NEAR(tmech::norm(tensor2{res.stress - target}), 0, 1e-12);
  EXPECT_NEAR(res.strain(0, 0), 0.2 / E, 1e-14);
  EXPECT_NEAR(res.strain(1, 1), -nu * 0.2 / E, 1e-14);
  EXPECT_NEAR(res.strain(0, 1), 0.1 / (2 * G), 1e-14);
  EXPECT_NEAR(res.strain(1, 0), res.strain(0, 1), 1e-16);
}

} // namespace
