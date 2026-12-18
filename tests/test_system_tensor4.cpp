#include <gtest/gtest.h>
#include <any>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>
#include <tmech/tmech.h>
#include <nlohmann/json.hpp>
#include "numsim-materials/core/derivatives.h"
#include "numsim-materials/core/material_base.h"
#include "numsim-materials/core/material_context.h"
#include "numsim-materials/core/tensor_identities.h"
#include "numsim-materials/core/traits.h"
#include "numsim-materials/materials/constant_scalar.h"
#include "numsim-materials/io/json_parameter_converter.h"
#include "numsim-materials/solvers/system.h"
#include "test_support.h"

namespace {

namespace nm = numsim::materials;
struct policy_2d : nm::material_policy_default { static constexpr std::size_t Dim = 2; };

template <typename Policy>
class fourth_order_row final : public nm::material_base<fourth_order_row<Policy>, Policy> {
public:
  using base = nm::material_base<fourth_order_row<Policy>, Policy>;
  using value_type = typename Policy::value_type;
  static constexpr auto Dim = Policy::Dim;
  using tensor4 = tmech::tensor<value_type, Dim, 4>;

  template <typename... Args>
  explicit fourth_order_row(Args&&... args)
      : base(std::forward<Args>(args)...), m_residual(base::template add_output<tensor4>("residual")),
        m_C(base::template add_input<tensor4>("solver", "C")), m_load(base::template add_input<value_type>("load", "value")) {
    base::add_callback(&fourth_order_row::compute, m_residual).reads(m_C, m_load).partials(m_residual, m_C, m_load);
  }

  static typename base::input_parameter_controller parameters() { return base::parameters(); }

  void compute() {
    m_residual = m_C.get() - m_load.get() * nm::sym_identity<value_type, Dim>();
    if (base::want_partials()) {
      nm::derivatives::identity<value_type, Dim>(4, &base::partial(m_residual, m_C));
      base::partial(m_residual, m_load) = -nm::sym_identity<value_type, Dim>();
    }
  }

private:
  tensor4& m_residual;
  nm::input_property<tensor4, nm::property_traits> const& m_C;
  nm::input_property<value_type, nm::property_traits> const& m_load;
};

template <typename Policy>
class fourth_order_target final : public nm::material_base<fourth_order_target<Policy>, Policy> {
public:
  using base = nm::material_base<fourth_order_target<Policy>, Policy>;
  using T = typename Policy::value_type;
  static constexpr auto Dim = Policy::Dim;
  using tensor4 = tmech::tensor<T, Dim, 4>;

  template <typename... Args>
  explicit fourth_order_target(Args&&... args)
      : base(std::forward<Args>(args)...), m_target(base::template add_output<tensor4>("value")) {
    base::add_callback(&fourth_order_target::compute, m_target).reads();
  }
  static typename base::input_parameter_controller parameters() { return base::parameters(); }
  void compute() {
    m_target = T{3} * nm::sym_identity<T, Dim>();
    m_target(0, 0, 1, 1) = T{0.4}; // Minor symmetry holds; major symmetry does not.
  }

private:
  tensor4& m_target;
};

template <typename Policy>
class fourth_order_target_row final : public nm::material_base<fourth_order_target_row<Policy>, Policy> {
public:
  using base = nm::material_base<fourth_order_target_row<Policy>, Policy>;
  using T = typename Policy::value_type;
  static constexpr auto Dim = Policy::Dim;
  using tensor4 = tmech::tensor<T, Dim, 4>;

  template <typename... Args>
  explicit fourth_order_target_row(Args&&... args)
      : base(std::forward<Args>(args)...), m_residual(base::template add_output<tensor4>("residual")),
        m_C(base::template add_input<tensor4>("solver", "C")), m_target(base::template add_input<tensor4>("target", "value")) {
    base::add_callback(&fourth_order_target_row::compute, m_residual).reads(m_C, m_target).partials(m_residual, m_C, m_target);
  }
  static typename base::input_parameter_controller parameters() { return base::parameters(); }
  void compute() {
    m_residual = m_C.get() - m_target.get();
    if (base::want_partials()) {
      nm::derivatives::identity<T, Dim>(4, &base::partial(m_residual, m_C));
      base::partial(m_residual, m_target) = -base::partial(m_residual, m_C);
    }
  }

private:
  tensor4& m_residual;
  nm::input_property<tensor4, nm::property_traits> const& m_C;
  nm::input_property<tensor4, nm::property_traits> const& m_target;
};

template <typename Policy>
void solve_fourth_order(std::string const& method) {
  using T = typename Policy::value_type;
  constexpr auto Dim = Policy::Dim;
  using tensor4 = tmech::tensor<T, Dim, 4>;
  nm::material_context<Policy> ctx;
  auto& solver{nm::test::add<nm::residual_system<Policy>>(ctx, "solver",
      {{"unknowns", std::vector<nm::system_unknown>{{"C", nm::unknown_kind::sym_tensor4}}},
       {"equations", std::vector<nm::system_equation>{{"rows::residual", "C"}}}, {"method", method}, {"tolerance", T{1e-12}}})};
  nm::test::add<nm::constant_scalar<Policy>>(ctx, "load", {{"value", T{2}}});
  nm::test::add<fourth_order_row<Policy>>(ctx, "rows");
  ctx.finalize();
  ctx.update();
  EXPECT_EQ(solver.iterations(), 1);
  tensor4 const expected{2 * nm::sym_identity<T, Dim>()};
  EXPECT_LT(nm::test::relative(ctx.template get<tensor4>("solver", "C"), expected), 1e-12);
  EXPECT_LT(nm::test::relative(ctx.template derivative<tensor4>("solver", "C", "load", "value"), nm::sym_identity<T, Dim>()), 1e-12);
}

TEST(SystemTensor4, NewtonUsesTheRankEightJacobianAndImplicitDerivative) {
  solve_fourth_order<nm::material_policy_default>("newton");
  solve_fourth_order<policy_2d>("newton");
}

TEST(SystemTensor4, FiniteDifferenceNewtonFindsTheSameRoot) {
  solve_fourth_order<nm::material_policy_default>("newton_fd");
}

TEST(SystemTensor4, PropagatesTheFullRankEightDerivative) {
  using Policy = nm::material_policy_default;
  using T = typename Policy::value_type;
  using tensor4 = tmech::tensor<T, Policy::Dim, 4>;
  using tensor8 = tmech::tensor<T, Policy::Dim, 8>;
  nm::material_context<Policy> ctx;
  nm::test::add<nm::residual_system<Policy>>(ctx, "solver",
      {{"unknowns", std::vector<nm::system_unknown>{{"C", nm::unknown_kind::sym_tensor4}}},
       {"equations", std::vector<nm::system_equation>{{"rows::residual", "C"}}}});
  nm::test::add<fourth_order_target<Policy>>(ctx, "target");
  nm::test::add<fourth_order_target_row<Policy>>(ctx, "rows");
  ctx.finalize();
  ctx.update();
  tensor4 expected{3 * nm::sym_identity<T, Policy::Dim>()};
  expected(0, 0, 1, 1) = T{0.4};
  EXPECT_LT(nm::test::relative(ctx.get<tensor4>("solver", "C"), expected), 1e-12);
  tensor8 identity;
  nm::derivatives::identity<T, Policy::Dim>(4, &identity);
  EXPECT_LT(nm::test::relative(ctx.derivative<tensor8>("solver", "C", "target", "value"), identity), 1e-12);
}

TEST(SystemTensor4, JsonReadsTheRankFourKind) {
  auto const registry{nm::make_default_json_registry<nlohmann::json>()};
  nlohmann::json const j = {{{"name", "C"}, {"kind", "sym_tensor4"}}};
  auto const unknowns{std::any_cast<std::vector<nm::system_unknown>>(registry.read(typeid(std::vector<nm::system_unknown>), j, "unknowns"))};
  ASSERT_EQ(unknowns.size(), 1u);
  EXPECT_EQ(unknowns.front().kind, nm::unknown_kind::sym_tensor4);
}

} // namespace
