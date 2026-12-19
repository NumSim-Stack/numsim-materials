#include "numsim-materials/materials/phase.h"
#include <gtest/gtest.h>
#include <any>
#include <cstddef>
#include <limits>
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
#include "numsim-materials/core/partial_check.h"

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

  static typename base::input_parameter_controller parameters() {
    auto para{base::parameters()};
    nm::optional<bool>(para, "invalid_jacobian", false);
    return para;
  }

  void compute() {
    m_residual = m_C.get() - m_load.get() * nm::sym_identity<value_type, Dim>();
    if (base::want_partials()) {
      nm::derivatives::identity<value_type, Dim>(4, &base::partial(m_residual, m_C));
      base::partial(m_residual, m_load) = -nm::sym_identity<value_type, Dim>();
      if (base::template get_parameter<bool>("invalid_jacobian"))
        base::partial(m_residual, m_C).raw_data()[0] = std::numeric_limits<value_type>::infinity();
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
      : base(std::forward<Args>(args)...), m_target(base::template add_output<tensor4>("value")),
        m_space({4, base::template get_parameter<nm::tensor_symmetry>("symmetry")}) {
    base::output_symmetry(m_target, m_space.descriptor().symmetry);
    base::add_callback(&fourth_order_target::compute, m_target).reads();
  }
  static typename base::input_parameter_controller parameters() {
    auto para{base::parameters()};
    nm::optional<nm::tensor_symmetry>(para, "symmetry", nm::tensor_symmetry::minor);
    return para;
  }
  void compute() {
    m_target = T{3} * nm::sym_identity<T, Dim>();
    m_target(0, 0, 1, 1) = T{0.4};
    if (m_space.descriptor().symmetry != nm::tensor_symmetry::minor) m_target(0, 0, 0, 1) = T{0.7};
    std::vector<T> packed(m_space.width());
    m_space.pack(m_target.raw_data(), packed.data());
    m_space.unpack(packed.data(), m_target.raw_data());
  }

private:
  tensor4& m_target;
  nm::tensor_space<T, Dim> m_space;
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
        m_C(base::template add_input<tensor4>("solver", "C")), m_target(base::template add_input<tensor4>("target", "value")),
        m_space({4, base::template get_parameter<nm::tensor_symmetry>("symmetry")}) {
    base::output_symmetry(m_residual, m_space.descriptor().symmetry);
    base::add_callback(&fourth_order_target_row::compute, m_residual).reads(m_C, m_target).partials(m_residual, m_C, m_target);
  }
  static typename base::input_parameter_controller parameters() {
    auto para{base::parameters()};
    nm::optional<nm::tensor_symmetry>(para, "symmetry", nm::tensor_symmetry::minor);
    return para;
  }
  void compute() {
    m_residual = m_C.get() - m_target.get();
    std::vector<T> residual(m_space.width());
    m_space.pack(m_residual.raw_data(), residual.data());
    residual[0] += T{0.2} * residual[1];
    m_space.unpack(residual.data(), m_residual.raw_data());
    if (base::want_partials()) {
      std::vector<T> jacobian(m_space.width() * m_space.width());
      for (std::size_t k{0}; k < m_space.width(); ++k) jacobian[k + k * m_space.width()] = 1;
      jacobian[m_space.width()] = T{0.2}; // Symmetric unknowns do not imply a symmetric Jacobian.
      m_space.unpack_derivative(m_space, jacobian.data(), base::partial(m_residual, m_C).raw_data());
      base::partial(m_residual, m_target) = -base::partial(m_residual, m_C);
    }
  }

private:
  tensor4& m_residual;
  nm::input_property<tensor4, nm::property_traits> const& m_C;
  nm::input_property<tensor4, nm::property_traits> const& m_target;
  nm::tensor_space<T, Dim> m_space;
};

template <typename Policy>
class full_copy final : public nm::material_base<full_copy<Policy>, Policy> {
public:
  using base = nm::material_base<full_copy<Policy>, Policy>;
  using T = typename Policy::value_type;
  using tensor4 = tmech::tensor<T, Policy::Dim, 4>;
  template <typename... Args>
  explicit full_copy(Args&&... args) : base(std::forward<Args>(args)...),
      m_y(base::template add_output<tensor4>("value")), m_x(base::template add_input<tensor4>("target", "value")) {
    base::output_symmetry(m_y, nm::tensor_symmetry::none);
    base::add_callback(&full_copy::compute, m_y).reads(m_x).partials(m_y, m_x);
  }
  static typename base::input_parameter_controller parameters() { return base::parameters(); }
  void compute() {
    m_y = m_x.get();
    if (base::want_partials()) nm::derivatives::identity<T, Policy::Dim>(4, &base::partial(m_y, m_x), true);
  }
private:
  tensor4& m_y;
  nm::input_property<tensor4, nm::property_traits> const& m_x;
};

TEST(SystemTensor4, DirectDerivativeProjectsSymmetricSeeds) {
  using Policy = nm::material_policy_default;
  using tensor8 = tmech::tensor<double, 3, 8>;
  for (auto symmetry : {nm::tensor_symmetry::minor, nm::tensor_symmetry::major, nm::tensor_symmetry::minor_major}) {
    nm::material_context<Policy> ctx;
    nm::test::add<fourth_order_target<Policy>>(ctx, "target", {{"symmetry", symmetry}});
    nm::test::add<full_copy<Policy>>(ctx, "copy");
    ctx.finalize();
    ctx.update();
    tensor8 expected;
    nm::tensor_space<double, 3>{{4, symmetry}}.identity(expected.raw_data());
    EXPECT_LT(nm::test::relative(ctx.derivative<tensor8>("copy", "value", "target", "value"), expected), 1e-12);
  }
}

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

TEST(SystemTensor4, RejectsInfiniteJacobiansEvenWhenTheSolveWouldReturnFiniteSensitivities) {
  using Policy = nm::material_policy_default;
  using tensor4 = tmech::tensor<double, 3, 4>;
  nm::material_context<Policy> ctx;
  nm::test::add<nm::residual_system<Policy>>(ctx, "solver",
      {{"unknowns", std::vector<nm::system_unknown>{{"C", nm::unknown_kind::sym_tensor4}}},
       {"equations", std::vector<nm::system_equation>{{"rows::residual", "C"}}}});
  nm::test::constant(ctx, "load", 0.);
  nm::test::add<fourth_order_row<Policy>>(ctx, "rows", {{"invalid_jacobian", true}});
  ctx.finalize();
  ctx.update();
  EXPECT_FALSE(nm::check_partials(ctx, "rows").empty());
  EXPECT_THROW(ctx.derivative<tensor4>("solver", "C", "load", "value"), nm::cutback_error);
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

template <typename Policy>
void solve_spaces() {
  using T = typename Policy::value_type;
  constexpr auto D = Policy::Dim;
  using tensor4 = tmech::tensor<T, D, 4>;
  using tensor8 = tmech::tensor<T, D, 8>;
  for (auto symmetry : {nm::tensor_symmetry::none, nm::tensor_symmetry::minor, nm::tensor_symmetry::major, nm::tensor_symmetry::minor_major}) {
    nm::tensor_space<T, D> const space{{4, symmetry}};
    for (std::string const method : {"newton", "newton_fd"}) {
      nm::material_context<Policy> ctx;
      nm::system_unknown unknown{"C"};
      unknown.tensor = nm::tensor_descriptor{4, symmetry};
      unknown.history = true;
      nm::test::add<nm::residual_system<Policy>>(ctx, "solver",
          {{"unknowns", std::vector<nm::system_unknown>{unknown}}, {"method", method},
           {"equations", std::vector<nm::system_equation>{{"rows::residual", "C"}}}});
      nm::test::add<fourth_order_target<Policy>>(ctx, "target", {{"symmetry", symmetry}});
      nm::test::add<fourth_order_target_row<Policy>>(ctx, "rows", {{"symmetry", symmetry}});
      ctx.finalize();
      ctx.update();
      EXPECT_LT(nm::test::relative(ctx.template get<tensor4>("solver", "C"), ctx.template get<tensor4>("target", "value")), 1e-10);
      tensor8 identity;
      space.identity(identity.raw_data());
      EXPECT_LT(nm::test::relative(ctx.template derivative<tensor8>("solver", "C", "target", "value"), identity), 1e-12);
      EXPECT_LT(nm::test::relative(ctx.template derivative<tensor8>("target", "value", "target", "value"), identity), 1e-12);
      EXPECT_TRUE(nm::check_partials(ctx, "rows").empty());
      if constexpr (D == 3) {
        auto const* slot{ctx.find("solver")->history_slot_of(ctx.find_property("solver", "C"))};
        ASSERT_NE(slot, nullptr);
        std::vector<T> stored(slot->width());
        slot->pack(stored.data());
        slot->unpack(stored.data());
        EXPECT_LT(nm::test::relative(ctx.template get<tensor4>("solver", "C"), ctx.template get<tensor4>("target", "value")), 1e-10);
      }
      ctx.commit();
      ctx.update();
      EXPECT_LT(nm::test::relative(ctx.template get<tensor4>("solver", "C"), ctx.template get<tensor4>("target", "value")), 1e-10);
    }
  }
}

TEST(SystemTensor4, DeclaredSpacesControlNewtonAndImplicitDerivatives) {
  solve_spaces<nm::material_policy_default>();
  solve_spaces<policy_2d>();
}

TEST(SystemTensor4, SpaceDimensionsAndOrthonormalCoordinates) {
  for (auto const& [symmetry, width] : {std::pair{nm::tensor_symmetry::none, 81u}, {nm::tensor_symmetry::minor, 36u},
                                      {nm::tensor_symmetry::major, 45u}, {nm::tensor_symmetry::minor_major, 21u}}) {
    nm::tensor_space<double, 3> const space{{4, symmetry}};
    EXPECT_EQ(space.width(), width);
    std::vector<double> basis(width), full(81), result(width);
    for (std::size_t k{0}; k < width; ++k) {
      std::fill(basis.begin(), basis.end(), 0.0);
      basis[k] = 1;
      space.unpack(basis.data(), full.data());
      space.pack(full.data(), result.data());
      for (std::size_t j{0}; j < width; ++j) EXPECT_NEAR(result[j], basis[j], 1e-14);
    }
  }
}

TEST(SystemTensor4, JsonReadsTheRankFourKind) {
  auto const registry{nm::make_default_json_registry<nlohmann::json>()};
  nlohmann::json const j = {{{"name", "C"}, {"kind", "sym_tensor4"}}};
  auto const unknowns{std::any_cast<std::vector<nm::system_unknown>>(registry.read(typeid(std::vector<nm::system_unknown>), j, "unknowns"))};
  ASSERT_EQ(unknowns.size(), 1u);
  EXPECT_EQ(unknowns.front().descriptor(), nm::system_unknown::legacy(nm::unknown_kind::sym_tensor4));
}

TEST(SystemTensor4, JsonReadsSeparateRankAndSymmetryAndRejectsAmbiguity) {
  auto const registry{nm::make_default_json_registry<nlohmann::json>()};
  auto const read{[&](nlohmann::json const& j) {
    return std::any_cast<std::vector<nm::system_unknown>>(registry.read(typeid(std::vector<nm::system_unknown>), j, "unknowns"));
  }};
  nlohmann::json j = {{{"name", "C"}, {"rank", 4}, {"symmetry", "minor_major"}}};
  auto const unknowns{read(j)};
  EXPECT_EQ(unknowns.front().descriptor().rank, 4u);
  EXPECT_EQ(unknowns.front().descriptor().symmetry, nm::tensor_symmetry::minor_major);
  for (auto rank : {4.5, -0.5, 1e100}) {
    j[0]["rank"] = rank;
    EXPECT_THROW(read(j), std::runtime_error);
  }
  j[0]["rank"] = 2;
  EXPECT_THROW(read(j), std::runtime_error);
  j[0]["rank"] = 4;
  j[0]["kind"] = "sym_tensor4";
  EXPECT_THROW(read(j), std::runtime_error);
}


TEST(SystemTensor4, PhaseChecksMinorSymmetryAndUsesTheSourceProjector) {
  using Policy = nm::material_policy_default;
  using tensor8 = tmech::tensor<double, 3, 8>;
  for (auto symmetry : {nm::tensor_symmetry::none, nm::tensor_symmetry::major, nm::tensor_symmetry::minor, nm::tensor_symmetry::minor_major}) {
    nm::material_context<Policy> ctx;
    nm::test::constant(ctx, "fraction", 1.);
    nm::test::add<fourth_order_target<Policy>>(ctx, "target", {{"symmetry", symmetry}});
    nm::test::add<nm::phase<Policy>>(ctx, "relay",
        {{"fraction_source", "fraction"}, {"tangent_source", "target"}, {"tangent_property", "value"}});
    if (symmetry == nm::tensor_symmetry::none || symmetry == nm::tensor_symmetry::major) {
      EXPECT_THROW(ctx.finalize(), std::invalid_argument);
      continue;
    }
    ctx.finalize();
    ctx.update();
    tensor8 expected;
    nm::tensor_space<double, 3>{{4, symmetry}}.identity(expected.raw_data());
    EXPECT_LT(nm::test::relative(ctx.derivative<tensor8>("relay", "tangent", "target", "value"), expected), 1e-12);
    EXPECT_TRUE(nm::check_partials(ctx, "relay").empty());
  }
}

TEST(SystemTensor4, StridedBlocksLeaveNeighbouringRowsUntouched) {
  nm::tensor_space<double, 3> space({2, nm::tensor_symmetry::minor});
  std::array<double, 81> full{}, result{};
  std::array<double, 48> matrix{};
  space.identity(full.data());
  matrix.fill(-1);
  space.pack_derivative(space, full.data(), matrix.data() + 1, 8);
  space.unpack_derivative(space, matrix.data() + 1, result.data(), 8);
  for (std::size_t i = 0; i < full.size(); ++i) EXPECT_NEAR(full[i], result[i], 1e-14);
  for (std::size_t i = 0; i < matrix.size(); i += 8) {
    EXPECT_EQ(matrix[i], -1);
    EXPECT_EQ(matrix[i + 7], -1);
  }
}

} // namespace

TEST(SystemTensor4, PicardRejectsCompensatingSpaceMismatches) {
  using Policy = nm::material_policy_default;
  nm::material_context<Policy> ctx;
  auto const minor = nm::tensor_symmetry::minor;
  auto const both = nm::tensor_symmetry::minor_major;
  nm::test::add<nm::residual_system<Policy>>(ctx, "solver",
      {{"unknowns", std::vector<nm::system_unknown>{{"C", nm::tensor_descriptor{4, both}}, {"D", nm::tensor_descriptor{4, minor}}}},
       {"method", std::string{"picard"}},
       {"equations", std::vector<nm::system_equation>{{"a::residual", "C"}, {"b::residual", "D"}}}});
  nm::test::add<fourth_order_target<Policy>>(ctx, "target");
  nm::test::add<fourth_order_target_row<Policy>>(ctx, "a", {{"symmetry", minor}});
  nm::test::add<fourth_order_target_row<Policy>>(ctx, "b", {{"symmetry", both}});
  try {
    ctx.finalize();
    FAIL() << "Picard accepted incompatible coordinate blocks";
  } catch (std::logic_error const& e) {
    EXPECT_TRUE(std::string{e.what()}.contains("Picard needs matching")) << e.what();
  }
}
