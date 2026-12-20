#include <gtest/gtest.h>
#include <array>
#include <concepts>
#include <string>
#include <tmech/tmech.h>
#include <utility>
#include <vector>
#include "numsim-materials/core/material_context.h"
#include "numsim-materials/materials/incremental_linear_elasticity.h"
#include "numsim-materials/materials/linear_elasticity.h"
#include "numsim-materials/driver/external_state_source.h"

// Contracts of the engine: folding constants and the order materials are created in change no result.

namespace {

namespace nm = numsim::materials;
using policy = nm::material_policy_default;
using T = policy::value_type;
using ctx_type = nm::material_context<policy>;
using param_type = policy::ParameterHandler;
using tensor2 = tmech::tensor<T, 3, 2>;

/// strain -> linear_elasticity "total" (constant tangent) -> incremental_linear_elasticity "inc", created in
/// `order`; returns the strain source.
nm::external_strain_source<policy> *build(ctx_type &ctx, std::vector<std::string> const &order) {
  nm::external_strain_source<policy> *strain{nullptr};
  for (auto const &name : order) {
    param_type p;
    p.insert<std::string>("name", name);
    if (name == "strain") {
      strain = &ctx.create<nm::external_strain_source<policy>>(p);
    } else if (name == "total") {
      p.insert<std::string>("strain_producer_name", "strain");
      p.insert<T>("K", 100.0);
      p.insert<T>("G", 40.0);
      ctx.create<nm::linear_elasticity<policy>>(p);
    } else {
      p.insert<std::string>("strain_source", "strain");
      p.insert<std::string>("tangent_source", "total");
      ctx.create<nm::incremental_linear_elasticity<policy>>(p);
    }
  }
  ctx.finalize();
  return strain;
}

TEST(EngineContracts, ExternalWritesAreVisibleAfterEveryUpdate) {
  ctx_type ctx;
  build(ctx, {"strain", "total", "inc"});
  tensor2 eps{};
  eps(0, 0) = 0.001;
  ctx.set_external("strain", "strain", eps);
  ctx.update();
  auto const first = ctx.get<tensor2>("total", "stress")(0, 0);
  eps(0, 0) *= 2;
  ctx.set_external("strain", "strain", eps);
  ctx.update();
  EXPECT_NEAR(ctx.get<tensor2>("total", "stress")(0, 0), 2 * first, 1e-12);
  EXPECT_THROW(ctx.set_external("total", "stress", eps), std::invalid_argument);
}

class saved_callback_probe final : public nm::material_base<saved_callback_probe, policy> {
  using base = nm::material_base<saved_callback_probe, policy>;
  using handle = base::callback_handle<true>;

  static_assert(std::same_as<decltype(std::declval<handle>().reads()), handle>);
  static_assert(std::same_as<decltype(std::declval<handle>().reads().stateful()), handle>);
  static_assert(std::same_as<decltype(std::declval<handle&>().stateful()), handle&>);

public:
  template <typename... Args>
  explicit saved_callback_probe(Args&&... args)
      : base(std::forward<Args>(args)...), m_value(base::add_output<T>("value")) {
    auto saved = base::add_callback(&saved_callback_probe::compute, m_value).reads();
    saved.stateful();
  }

private:
  void compute() { m_value = ++m_calls; }

  T& m_value;
  int m_calls{0};
};

TEST(EngineContracts, ACallbackHandleCanBeSavedAndUsedInALaterStatement) {
  ctx_type ctx;
  param_type parameters;
  parameters.insert<std::string>("name", "saved");
  ctx.create<saved_callback_probe>(parameters);
  ctx.finalize();
  ctx.update();
  EXPECT_DOUBLE_EQ(ctx.get<T>("saved", "value"), 1);
  ctx.update();
  EXPECT_DOUBLE_EQ(ctx.get<T>("saved", "value"), 2);
}

class parameter_write_probe final : public nm::material_base<parameter_write_probe, policy> {
  using base = nm::material_base<parameter_write_probe, policy>;

public:
  template <typename... Args>
  explicit parameter_write_probe(Args&&... args)
      : base(std::forward<Args>(args)...), m_value(base::add_output<T>("value")) {
    base::add_callback(&parameter_write_probe::compute, m_value);
  }

  nm::material_interface<policy>* target{};

private:
  void compute() { target->set_parameter<T>("K", 200.0); }

  T& m_value;
};

TEST(EngineContracts, ParameterWriteFromAnotherMaterialsCallbackIsRejected) {
  ctx_type ctx;
  param_type strain_parameters, elastic_parameters, probe_parameters;
  strain_parameters.insert<std::string>("name", "strain");
  elastic_parameters.insert<std::string>("name", "elastic");
  elastic_parameters.insert<std::string>("strain_producer_name", "strain");
  elastic_parameters.insert<T>("K", 100.0);
  elastic_parameters.insert<T>("G", 40.0);
  probe_parameters.insert<std::string>("name", "probe");
  ctx.create<nm::external_strain_source<policy>>(strain_parameters);
  auto& elastic = ctx.create<nm::linear_elasticity<policy>>(elastic_parameters);
  auto& probe = ctx.create<parameter_write_probe>(probe_parameters);
  probe.target = &elastic;
  ctx.finalize();
  EXPECT_THROW(ctx.update(), std::logic_error);
  ctx.revert();
  EXPECT_NO_THROW(elastic.set_parameter<T>("K", 120.0));
}

/// The stresses of four steps, the stiffness changed by set_parameter() before the third.
std::vector<tensor2> run(ctx_type &ctx, nm::external_strain_source<policy> &strain) {
  std::vector<tensor2> stresses;
  tensor2 eps;
  for (int step{0}; step < 4; ++step) {
    if (step == 2)
      dynamic_cast<nm::linear_elasticity<policy> &>(*ctx.find("total")).set_parameter<T>("K", 150.0);
    tensor2 const old{eps};
    eps(0, 0) += 1e-3;
    eps(0, 1) = eps(1, 0) = 5e-4 * step;
    strain.bind(old, eps);
    ctx.update();
    ctx.commit();
    stresses.push_back(ctx.get<tensor2>("inc", "stress"));
    stresses.push_back(ctx.get<tensor2>("total", "stress"));
  }
  return stresses;
}

void expect_same(std::vector<tensor2> const &a, std::vector<tensor2> const &b) {
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t i{0}; i < a.size(); ++i)
    EXPECT_LE(tmech::norm(a[i] - b[i]), 1e-12 * (1 + tmech::norm(a[i]))) << "result " << i;
}

std::vector<std::string> const created{"strain", "total", "inc"};

TEST(EngineContracts, FoldingConstantsChangesNoResult) {
  ctx_type folded, unfolded;
  auto *a{build(folded, created)};
  auto *b{build(unfolded, created)};
  unfolded.fold_constants(false);
  expect_same(run(folded, *a), run(unfolded, *b));
  EXPECT_TRUE(folded.is_constant("total", "tangent"));
}

TEST(EngineContracts, TheCreationOrderChangesNoResult) {
  ctx_type forward, backward;
  auto *a{build(forward, created)};
  auto *b{build(backward, {"inc", "total", "strain"})};
  expect_same(run(forward, *a), run(backward, *b));
}

TEST(EngineContracts, PointersAreNeverVerifiable) {
  // a pointer compares by address, not by what it points to
  EXPECT_FALSE(nm::detail::verifiable<double const *>);
  EXPECT_FALSE(nm::detail::verifiable<tensor2 *>);
  EXPECT_TRUE(nm::detail::verifiable<tensor2>);
}

} // namespace
