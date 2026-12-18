#include "numsim-materials/materials/self_consistent_residual.h"
#include "numsim-materials/mean_field/kernel_registry.h"
#include "numsim-materials/solvers/system.h"
#include "test_support.h"
#include <gtest/gtest.h>

namespace {
namespace nm = numsim::materials;
using policy = nm::material_policy_default;
using tensor4 = tmech::tensor<double, 3, 4>;
using tensor8 = tmech::tensor<double, 3, 8>;
using spec = nm::object_spec<policy::ParameterHandler>;
using nm::test::relative;

class scs_phase final : public nm::material_base<scs_phase, policy> {
public:
  using base = nm::material_base<scs_phase, policy>;
  template <typename... Args>
  explicit scs_phase(Args &&...args)
      : base(std::forward<Args>(args)...), C(base::add_output<tensor4>("tangent")), c(base::add_output<double>("volume_fraction")),
        load(base::add_input<double>("load", "value")), fraction_load(base::add_input<double>("fraction_load", "value")),
        K(base::get_parameter<double>("K")), G(base::get_parameter<double>("G")) {
    fraction = base::get_parameter<double>("fraction");
    base::add_callback(&scs_phase::compute_fraction, c).reads(fraction_load).partials(c, fraction_load);
    base::add_callback(&scs_phase::compute, C).reads(load).partials(C, load);
  }
  static input_parameter_controller parameters() {
    auto p = base::parameters();
    nm::required<double>(p, "K");
    nm::required<double>(p, "G");
    nm::required<double>(p, "fraction");
    return p;
  }
  void compute_fraction() {
    double const sign = fraction > 0.5 ? -1 : 1;
    c = fraction + sign * fraction_load.get();
    if (base::want_partials())
      base::partial(c, fraction_load) = sign;
  }
  void compute() {
    C = nm::isotropic_stiffness<double, 3>(K * load.get(), G);
    // Fixed anisotropy also exercises a reference medium outside the isotropic
    // subspace.
    C(0, 0, 0, 0) += G * 0.4;
    if (base::want_partials())
      base::partial(C, load) = 3 * K * nm::vol_projector<double, 3>();
  }

private:
  tensor4 &C;
  double &c;
  nm::input_property<double, nm::property_traits> const &load, &fraction_load;
  double K, G, fraction;
};

struct solution {
  tensor4 C, derivative, fraction_derivative;
  int iterations;
};
solution solve(std::string method, std::string reference, double load = 1, bool compare = false, int max_iter = 30,
               double fraction_load = 0) {
  nm::material_context<policy> ctx;
  nm::test::constant(ctx, "load", load);
  nm::test::constant(ctx, "fraction_load", fraction_load);
  nm::test::add<scs_phase>(ctx, "matrix", {{"K", 3.0}, {"G", 1.0}, {"fraction", 0.7}});
  nm::test::add<scs_phase>(ctx, "inclusion", {{"K", 30.0}, {"G", 12.0}, {"fraction", 0.3}});
  std::map<std::string, spec> shapes{{"matrix", {"sphere", {}}}, {"inclusion", {"cylinder", {}}}};
  nm::test::add<nm::self_consistent_residual<policy>>(ctx, "scs",
                                                      {{"phases", std::vector<std::string>{"matrix", "inclusion"}},
                                                       {"shapes", shapes},
                                                       {"unknown_source", "solver::correction"},
                                                       {"reference", reference},
                                                       {"scale", 10.0},
                                                       {"quadrature", "lebedev"},
                                                       {"lebedev_degree", 41}});
  auto &solver = nm::test::add<nm::residual_system<policy>>(
      ctx, "solver",
      {{"unknowns", std::vector<nm::system_unknown>{{"correction", nm::unknown_kind::sym_tensor4}}},
       {"equations", std::vector<nm::system_equation>{{"scs::residual", "correction"}}},
       {"method", method},
       {"tolerance", 1e-11},
       {"max_iter", max_iter}});
  ctx.finalize();
  ctx.update();
  tensor4 const C = ctx.get<tensor4>("scs", "tangent");
  EXPECT_LT(tmech::norm(ctx.get<tensor4>("scs", "residual")), 1e-10);
  tensor4 const A = (0.7 - fraction_load) * ctx.get<tensor4>("scs", "concentration_matrix") +
                    (0.3 + fraction_load) * ctx.get<tensor4>("scs", "concentration_inclusion");
  EXPECT_LT(relative(A, nm::sym_identity<double, 3>()), 1e-12);
  if (compare) {
    policy::ParameterHandler p;
    p.insert<std::map<std::string, spec>>("shapes", std::move(shapes));
    p.insert<std::string>("reference", std::string{reference});
    p.insert<std::string>("quadrature", std::string{"lebedev"});
    p.insert<int>("lebedev_degree", 41);
    p.insert<int>("max_iterations", 500);
    auto kernel = nm::mean_field::kernel_registry<policy>::instance().make(spec{"self_consistent", std::move(p)});
    kernel->bind({"matrix", "inclusion"});
    auto const &Cm = ctx.get<tensor4>("matrix", "tangent");
    auto const &Ci = ctx.get<tensor4>("inclusion", "tangent");
    std::vector<nm::mean_field::phase_view<double>> phases{{0.7, &Cm, nullptr}, {0.3, &Ci, nullptr}};
    std::vector<tensor4> concentration(2);
    kernel->concentrations(phases, concentration);
    tensor4 const expected = 0.7 * tmech::dcontract(Cm, concentration[0]) + 0.3 * tmech::dcontract(Ci, concentration[1]);
    EXPECT_LT(relative(C, expected), reference == "anisotropic" ? 1e-8 : 1e-5);
  }
  tensor4 const derivative = ctx.derivative<tensor4>("scs", "tangent", "load", "value");
  ctx.update();
  EXPECT_LT(relative(C, ctx.get<tensor4>("scs", "tangent")), 1e-12);
  return {C, derivative, ctx.derivative<tensor4>("scs", "tangent", "fraction_load", "value"), solver.iterations()};
}

TEST(SelfConsistentSystem, HillDerivativeMatchesActualDiscreteRule) {
  tensor4 C = nm::isotropic_stiffness<double, 3>(3, 1);
  C(0, 0, 0, 0) += 2;
  C(0, 0, 1, 1) += 0.3; // Minor symmetry only: no symmetric-Jacobian assumption.
  auto rule = nm::polarisation::rule<double>({1, 2, 4}, tmech::tensor<double, 3, 2>{tmech::eye<double, 3, 2>()},
                                             {nm::polarisation::quadrature::lebedev, 41, nm::polarisation::azimuth_mapping::balanced});
  auto [P, dP] = nm::polarisation::hill_with_derivative<double>(rule, C);
  EXPECT_LT(relative(P, nm::polarisation::hill<double>(rule, C)), 1e-14);
  nm::tensor_space<double, 3> space({4, nm::tensor_symmetry::minor});
  std::array<double, 36 * 36> matrix{};
  space.pack_derivative(space, dP.raw_data(), matrix.data());
  for (std::size_t col = 0; col < 36; ++col) {
    std::array<double, 36> unit{};
    unit[col] = 1;
    tensor4 H, expected;
    space.unpack(unit.data(), H.raw_data());
    space.unpack(matrix.data() + 36 * col, expected.raw_data());
    double const h = 1e-5;
    tensor4 fd =
        (nm::polarisation::hill<double>(rule, tensor4{C + h * H}) - nm::polarisation::hill<double>(rule, tensor4{C - h * H})) / (2 * h);
    EXPECT_LT(tmech::norm(tensor4{fd - expected}), 1e-9) << col;
  }
}
TEST(SelfConsistentSystem, NewtonAndImplicitDerivative) {
  for (auto reference : {"anisotropic", "isotropised"}) {
    auto a = solve("newton", reference, 1, true);
    auto fd = solve("newton_fd", reference);
    EXPECT_LT(relative(a.C, fd.C), 1e-9);
    EXPECT_LT(a.iterations, 10);
    double const h = 1e-4;
    tensor4 derivative = (solve("newton", reference, 1 + h).C - solve("newton", reference, 1 - h).C) / (2 * h);
    EXPECT_LT(relative(a.derivative, derivative), 1e-7);
    tensor4 fraction_derivative =
        (solve("newton", reference, 1, false, 30, h).C - solve("newton", reference, 1, false, 30, -h).C) / (2 * h);
    EXPECT_LT(relative(a.fraction_derivative, fraction_derivative), 1e-6);
  }
}
TEST(SelfConsistentSystem, IterationLimitIsReported) { EXPECT_THROW(solve("newton", "anisotropic", 1, false, 1), nm::cutback_error); }
} // namespace
