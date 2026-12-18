#include "posix_threads.h"
#include "numsim-materials/core/partial_check.h"
#include <exception>
#include "numsim-materials/materials/phase.h"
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
               double fraction_load = 0, bool relays = true) {
  nm::material_context<policy> ctx;
  nm::test::constant(ctx, "load", load);
  nm::test::constant(ctx, "fraction_load", fraction_load);
  nm::test::add<scs_phase>(ctx, relays ? "matrix_source" : "matrix", {{"K", 3.0}, {"G", 1.0}, {"fraction", 0.7}});
  nm::test::add<scs_phase>(ctx, relays ? "inclusion_source" : "inclusion", {{"K", 30.0}, {"G", 12.0}, {"fraction", 0.3}});
  if (relays)
    for (auto name : {std::string{"matrix"}, std::string{"inclusion"}})
      nm::test::add<nm::phase<policy>>(
          ctx, name,
          {{"tangent_source", name + "_source"}, {"fraction_source", name + "_source"}, {"fraction_property", "volume_fraction"}});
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
    for (auto const& error : nm::check_partials(ctx, "scs", 1e-5)) ADD_FAILURE() << error;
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

TEST(SelfConsistentSystem, NewtonAndImplicitDerivative) {
  for (auto reference : {"anisotropic", "isotropised"}) {
    auto a = solve("newton", reference, 1, true);
    auto direct = solve("newton", reference, 1, false, 30, 0, false);
    EXPECT_LT(relative(a.C, direct.C), 1e-12);
    EXPECT_LT(relative(a.derivative, direct.derivative), 1e-12);
    EXPECT_LT(relative(a.fraction_derivative, direct.fraction_derivative), 1e-12);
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
TEST(SelfConsistentSystem, PartialStorageScalesLinearlyWithPhaseCount) {
  for (std::size_t count : {2u, 20u}) {
    nm::material_context<policy> ctx;
    std::vector<std::string> phases;
    std::map<std::string, spec> shapes;
    for (std::size_t r = 0; r < count; ++r) {
      phases.push_back("phase_" + std::to_string(r));
      shapes.emplace(phases.back(), spec{"sphere", {}});
    }
    auto &material = nm::test::add<nm::self_consistent_residual<policy>>(ctx, "scs",
                                                                         {{"phases", phases},
                                                                          {"shapes", shapes},
                                                                          {"unknown_source", "solver::correction"},
                                                                          {"quadrature", "lebedev"},
                                                                          {"lebedev_degree", 3}});
    std::size_t rank8 = 0;
    for (auto const &partial : material.partials())
      if (partial.block->out_rank() == 4 && partial.block->in_rank() == 4)
        ++rank8;
    // Permit a few extra local blocks, but reject dense cross-phase zero allocations.
    EXPECT_LE(rank8, 12 * count + 5);
  }
}
} // namespace

#if defined(__SANITIZE_ADDRESS__)
#define NM_SCS_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define NM_SCS_ASAN 1
#endif
#endif

TEST(SelfConsistentSystem, NewtonFitsSmallWorkerStack) {
#if defined(_WIN32) || !defined(__OPTIMIZE__) || defined(NM_SCS_ASAN)
  GTEST_SKIP() << "requires optimized pthread build without sanitizer instrumentation";
#else
  pthread_attr_t attr;
  ASSERT_EQ(pthread_attr_init(&attr), 0);
  ASSERT_EQ(pthread_attr_setstacksize(&attr, 128 * 1024), 0);
  pthread_t worker;
  std::exception_ptr failure;
  auto run = [](void* result) -> void* {
    try {
      (void)solve("newton", "anisotropic");
      (void)solve("newton", "isotropised");
    } catch (...) {
      *static_cast<std::exception_ptr*>(result) = std::current_exception();
    }
    return nullptr;
  };
  ASSERT_EQ(pthread_create(&worker, &attr, run, &failure), 0);
  pthread_attr_destroy(&attr);
  ASSERT_EQ(pthread_join(worker, nullptr), 0);
  if (failure) std::rethrow_exception(failure);
#endif
}
