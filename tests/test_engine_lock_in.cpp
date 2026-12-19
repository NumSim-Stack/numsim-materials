// Pins property_engine's observable results at the seams a split of the class cuts: graph and dump, derivative
// plans, residual systems, constant folding, revert and restore. Values are those of the engine before the split.
#include <cmath>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <tmech/tmech.h>
#include "../benchmark/j2_residual_system.h"
#include "numsim-materials/core/errors.h"
#include "numsim-materials/core/material_base.h"
#include "numsim-materials/core/material_context.h"
#include "numsim-materials/core/parameter_helpers.h"
#include "numsim-materials/core/partial_check.h"
#include "numsim-materials/core/tensor_identities.h"
#include "numsim-materials/driver/external_state_source.h"
#include "numsim-materials/solvers/system.h"
#include "numsim-materials/umat/json_model.h"
#include "test_support.h"

namespace {

namespace nm = numsim::materials;
namespace bm = numsim::materials::benchmark;
using policy = nm::material_policy_default;
using T = policy::value_type;
using ctx_type = nm::material_context<policy>;
using param_type = policy::ParameterHandler;
using tensor2 = tmech::tensor<T, 3, 2>;
using tensor4 = tmech::tensor<T, 3, 4>;
using system_type = nm::residual_system<policy>;

/// Weighted sum of the entries: a permutation of them changes it.
T checksum(tensor2 const &t) {
  T s{0};
  for (std::size_t i{0}; i < 3; ++i)
    for (std::size_t j{0}; j < 3; ++j)
      s += static_cast<T>(1 + i + 3 * j) * t(i, j);
  return s;
}
T checksum(tensor4 const &t) {
  T s{0};
  for (std::size_t i{0}; i < 3; ++i)
    for (std::size_t j{0}; j < 3; ++j)
      for (std::size_t k{0}; k < 3; ++k)
        for (std::size_t l{0}; l < 3; ++l)
          s += static_cast<T>(1 + i + 3 * j + 9 * k + 27 * l) * t(i, j, k, l);
  return s;
}

/// Relative to the pinned value; the split moves code, so only the compiler may change the last bits.
void expect_pinned(T value, T pinned, char const *what) { EXPECT_NEAR(value, pinned, 1e-10 * std::abs(pinned)) << what; }
template <typename V> void expect_pinned(V const &value, T sum, T norm, char const *what) {
  EXPECT_NEAR(checksum(value), sum, 1e-10 * std::abs(sum)) << what;
  EXPECT_NEAR(tmech::norm(value), norm, 1e-10 * norm) << what;
}

std::string key(const numsim::core::property_base<nm::property_traits> *prop) {
  return prop->traits().id.owner + "::" + prop->traits().id.name;
}

std::string graph_text(nm::property_graph const &g) {
  std::ostringstream out;
  for (auto const &n : g.nodes)
    out << key(n.property) << (n.history ? " h" : "") << (n.constant ? " c" : "") << (n.stateful ? " s" : "")
        << (n.routed ? " r" : "") << (n.callback ? " cb" : "") << '\n';
  for (auto const &e : g.edges)
    out << key(e.from) << " -> " << key(e.to) << " (" << nm::to_string(e.kind) << ")\n";
  return out.str();
}

std::string dump_text(ctx_type const &ctx) {
  testing::internal::CaptureStderr();
  ctx.dump();
  return testing::internal::GetCapturedStderr();
}

// --- the Hencky chain: F -> log_strain -> elastic_strain (thermal) -> linear_stress -> first Piola ---

constexpr T K{166.67}, G{76.92}, T0{20};

std::unique_ptr<ctx_type> hencky() {
  auto owner{std::make_unique<ctx_type>()};
  nm::umat::make_json_builder<policy>(R"({"materials": [
    {"type": "external_deformation_gradient_source", "name": "F"},
    {"type": "deformation_gradient_kinematics", "name": "kinematics", "deformation_gradient_source": "F"},
    {"type": "constant_scalar", "name": "K", "value": 166.67},
    {"type": "constant_scalar", "name": "G", "value": 76.92},
    {"type": "isotropic_tangent", "name": "stiffness", "K_source": "K", "G_source": "G"},
    {"type": "external_scalar_source", "name": "temperature"},
    {"type": "constant_scalar", "name": "alpha", "value": 1e-4},
    {"type": "thermal_eigenstrain", "name": "thermal", "alpha_source": "alpha::value", "reference_temperature": 20.0},
    {"type": "log_strain", "name": "log_strain", "deformation_gradient_source": "F"},
    {"type": "elastic_strain", "name": "elastic_strain", "strain_source": "log_strain", "eigenstrain_sources": ["thermal"]},
    {"type": "linear_stress", "name": "tau", "tangent_source": "stiffness", "strain_source": "elastic_strain"},
    {"type": "kirchhoff_to_first_piola", "name": "hencky", "stress_source": "tau", "tangent_source": "stiffness",
     "strain_source": "log_strain", "kinematics_source": "kinematics"}]})")(*owner, {});
  return owner;
}

/// Stretch, rotation and shear.
tensor2 general_F() {
  tmech::tensor<T, 3, 1> axis;
  axis(0) = 1, axis(1) = 2, axis(2) = 2;
  tensor2 U{nm::test::stretch(1.25, 0.9, 1.1)};
  U(0, 1) = U(1, 0) = 0.15;
  tensor2 F{nm::rotation(tmech::tensor<T, 3, 1>{axis / 3}, T{0.7}) * U};
  F(0, 1) += 0.2;
  return F;
}

void bind_hencky(ctx_type &ctx) {
  dynamic_cast<nm::external_deformation_gradient_source<policy> *>(ctx.find("F"))->bind(tmech::eye<T, 3, 2>(), general_F());
  dynamic_cast<nm::external_scalar_source<policy> *>(ctx.find("temperature"))->bind(T0, T0 + 40);
  ctx.update();
}

// --- J2 as a residual system (the benchmark's models) ---

constexpr T sigma_0{50.0}, H{1000.0}, alpha{1e-5}, T_ref{20}, T_now{320};

tensor2 shear(T g) {
  tensor2 e;
  e(0, 1) = e(1, 0) = g;
  e(0, 0) = 0.3 * g;
  e(2, 2) = -0.1 * g;
  return e;
}

nm::external_strain_source<policy> &strain_of(ctx_type &ctx) {
  return dynamic_cast<nm::external_strain_source<policy> &>(*ctx.find("strain"));
}
system_type &system_of(ctx_type &ctx, char const *name = "plastic") { return dynamic_cast<system_type &>(*ctx.find(name)); }

// --- a symmetric tensor unknown: R = X + b tr(X) X - eps ---

class tensor_rows final : public nm::material_base<tensor_rows, policy> {
public:
  using base = nm::material_base<tensor_rows, policy>;
  using input_parameter_controller = base::input_parameter_controller;

  template <typename... Args>
  explicit tensor_rows(Args &&...args)
      : base(std::forward<Args>(args)...), m_R(base::add_output<tensor2>("rX")), m_X(base::add_input<tensor2>("solver", "X")),
        m_eps(base::add_input<tensor2>("strain", "strain")) {
    base::add_callback(&tensor_rows::compute, m_R).reads(m_X, m_eps).partials(m_R, m_X, m_eps);
  }

  static input_parameter_controller parameters() { return base::parameters(); }

  void compute() {
    constexpr T b{2};
    auto const &X{m_X.get()};
    m_R = X + b * tmech::trace(X) * X - m_eps.get();
    if (!base::want_partials())
      return;
    auto const &I4{nm::sym_identity<T, 3>()};
    base::partial(m_R, m_X) = tensor4{I4 + b * (tmech::otimes(X, tmech::eye<T, 3, 2>()) + tmech::trace(X) * I4)};
    base::partial(m_R, m_eps) = tensor4{-I4};
  }

private:
  tensor2 &m_R;
  nm::input_property<tensor2, nm::property_traits> const &m_X;
  nm::input_property<tensor2, nm::property_traits> const &m_eps;
};

std::unique_ptr<ctx_type> tensor_system(std::string const &method) {
  auto owner{std::make_unique<ctx_type>()};
  auto &ctx{*owner};
  param_type p;
  p.insert<std::string>("name", "strain");
  ctx.create<nm::external_strain_source<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "solver");
  p.insert<std::string>("method", method);
  p.insert<double>("tolerance", 1e-12);
  p.insert<int>("max_iter", 200);
  p.insert<std::vector<nm::system_unknown>>("unknowns", {{"X", nm::unknown_kind::sym_tensor}});
  p.insert<std::vector<nm::system_equation>>("equations", {{"rows::rX", "X"}});
  ctx.create<system_type>(p);
  p.clear();
  p.insert<std::string>("name", "rows");
  ctx.create<tensor_rows>(p);
  ctx.finalize();
  return owner;
}

tensor2 const eps0{0.03, 0.01, 0.00, 0.01, 0.05, 0.02, 0.00, 0.02, 0.07};

// --- constant folding: "value" = factor * source (factor alone), counting its callback ---

class counted final : public nm::material_base<counted, policy> {
public:
  using base = nm::material_base<counted, policy>;
  using input_parameter_controller = base::input_parameter_controller;

  template <typename... Args>
  explicit counted(Args &&...args)
      : base(std::forward<Args>(args)...), m_value(base::add_output<T>("value")),
        m_factor(base::get_parameter<T>("factor")) {
    if (auto const &source{base::get_parameter<std::string>("source")}; !source.empty())
      m_source = &base::add_input<T>(source, base::get_parameter<std::string>("property"));
    base::add_callback(&counted::compute, m_value).reads(m_source);
  }

  static input_parameter_controller parameters() {
    input_parameter_controller para{base::parameters()};
    nm::optional<T>(para, "factor", T{1});
    nm::optional<std::string>(para, "source", std::string{});
    nm::optional<std::string>(para, "property", std::string{"value"});
    return para;
  }

  void compute() {
    ++calls;
    m_value = m_factor * (m_source ? m_source->get() : T{1});
  }

  int calls{0};

private:
  T &m_value;
  T const &m_factor;
  nm::input_property<T, nm::property_traits> const *m_source{nullptr};
};

counted &make_counted(ctx_type &ctx, std::string const &name, T factor, std::string const &source = {},
                      std::string const &property = "value") {
  param_type p;
  p.insert<std::string>("name", name);
  p.insert<T>("factor", factor);
  p.insert<std::string>("source", source);
  p.insert<std::string>("property", property);
  return ctx.create<counted>(p);
}

} // namespace

TEST(EngineLockIn, TheHenckyGraphAndDump) {
  auto ctx{hencky()};
  ctx->finalize();
  EXPECT_EQ(graph_text(ctx->graph()), R"(F::deformation_gradient h
kinematics::inverse cb
kinematics::determinant r
K::value c cb
G::value c cb
stiffness::tangent c cb
temperature::state h
alpha::value c cb
thermal::eigenstrain cb
log_strain::strain cb
log_strain::d_strain_d_deformation_gradient r
elastic_strain::strain cb
tau::stress cb
hencky::stress cb
hencky::tangent cb
F::deformation_gradient -> kinematics::inverse (declared read)
F::deformation_gradient -> log_strain::strain (declared read)
G::value -> stiffness::tangent (declared read)
K::value -> stiffness::tangent (declared read)
alpha::value -> thermal::eigenstrain (declared read)
elastic_strain::strain -> tau::stress (declared read)
hencky::stress -> hencky::tangent (callback order)
kinematics::inverse -> hencky::stress (declared read)
kinematics::inverse -> hencky::tangent (declared read)
kinematics::inverse -> kinematics::determinant (written_by)
log_strain::d_strain_d_deformation_gradient -> hencky::tangent (declared read)
log_strain::strain -> elastic_strain::strain (declared read)
log_strain::strain -> log_strain::d_strain_d_deformation_gradient (written_by)
stiffness::tangent -> hencky::tangent (declared read)
stiffness::tangent -> tau::stress (declared read)
tau::stress -> hencky::stress (declared read)
temperature::state -> thermal::eigenstrain (declared read)
thermal::eigenstrain -> elastic_strain::strain (declared read)
)");
  EXPECT_EQ(dump_text(*ctx), R"(=== Property execution order (15 properties) ===
  F::deformation_gradient (no callback)
  kinematics::inverse
  kinematics::determinant (by its writer)
  K::value (constant)
  G::value (constant)
  stiffness::tangent (constant)
  temperature::state (no callback)
  alpha::value (constant)
  thermal::eigenstrain
  log_strain::strain
  log_strain::d_strain_d_deformation_gradient (by its writer)
  elastic_strain::strain
  tau::stress
  hencky::stress
  hencky::tangent
)");
  std::string materials;
  for (auto const *mat : ctx->execution_order())
    materials += mat->name() + " ";
  EXPECT_EQ(materials, "F kinematics K G stiffness temperature alpha thermal log_strain elastic_strain tau hencky ");
}

TEST(EngineLockIn, TheJ2SystemGraphAndDump) {
  ctx_type ctx;
  bm::j2_return_build(K, G, sigma_0, H, alpha, T_ref)(ctx);
  ctx.finalize();
  EXPECT_EQ(graph_text(ctx.graph()), R"(strain::strain h
temperature::state h
alpha::value c cb
thermal::eigenstrain cb
plastic::dlambda
j2::stress cb
j2::equivalent_plastic_strain h r
j2::plastic_strain h r
j2::residual r
alpha::value -> thermal::eigenstrain (declared read)
j2::stress -> j2::equivalent_plastic_strain (written_by)
j2::stress -> j2::plastic_strain (written_by)
j2::stress -> j2::residual (written_by)
plastic::dlambda -> j2::stress (declared read)
strain::strain -> j2::stress (declared read)
temperature::state -> thermal::eigenstrain (declared read)
thermal::eigenstrain -> j2::stress (declared read)
j2::residual -> plastic::dlambda (local)
)");
  EXPECT_EQ(dump_text(ctx), R"(=== Property execution order (9 properties) ===
  strain::strain (no callback)
  temperature::state (no callback)
  alpha::value (constant)
  thermal::eigenstrain
  plastic::dlambda (no callback)
  j2::stress
  j2::equivalent_plastic_strain (by its writer)
  j2::plastic_strain (by its writer)
  j2::residual (by its writer)
)");
}

TEST(EngineLockIn, HenckyDerivativesRequestedBeforeTheUpdate) {
  auto ctx{hencky()};
  ctx->finalize();
  auto const &dE{ctx->derivative<tensor4>("log_strain", "strain", "F", "deformation_gradient")};
  auto const &dP{ctx->derivative<tensor4>("hencky", "stress", "F", "deformation_gradient")};
  auto const &dP_dT{ctx->derivative<tensor2>("hencky", "stress", "temperature", "state")};
  bind_hencky(*ctx);
  expect_pinned(ctx->get<tensor2>("hencky", "stress"), 318.42154451865343, 73.86206203275438, "P");
  expect_pinned(dE, 335.9593859735046, 2.5121807852610023, "dE/dF");
  expect_pinned(dP, 68772.560632960216, 751.75194087789191, "dP/dF");
  expect_pinned(dP_dT, -0.69923479532864463, 0.090471855511076282, "dP/dT");
  EXPECT_LT(nm::test::relative(dP, ctx->get<tensor4>("hencky", "tangent")), 1e-12);
}

TEST(EngineLockIn, HenckyDerivativesRequestedOnAnEvaluatedContextAreFilledAtOnce) {
  auto ctx{hencky()};
  ctx->finalize();
  bind_hencky(*ctx);
  auto const &dE{ctx->derivative<tensor4>("log_strain", "strain", "F", "deformation_gradient")};
  expect_pinned(dE, 335.9593859735046, 2.5121807852610023, "dE/dF");
  auto const &dP{ctx->derivative<tensor4>("hencky", "stress", "F", "deformation_gradient")};
  expect_pinned(dP, 68772.560632960216, 751.75194087789191, "dP/dF");
  ctx->update();
  expect_pinned(dP, 68772.560632960216, 751.75194087789191, "dP/dF after an update");
}

TEST(EngineLockIn, J2ReturnFoldsThroughTheSystemOverTwoSteps) {
  ctx_type ctx;
  bm::j2_return_build(K, G, sigma_0, H, alpha, T_ref)(ctx);
  ctx.finalize();
  auto const &dS{ctx.derivative<tensor4>("j2", "stress", "strain", "strain")};
  auto const &dS_dT{ctx.derivative<tensor2>("j2", "stress", "temperature", "state")};
  dynamic_cast<nm::external_scalar_source<policy> &>(*ctx.find("temperature")).bind(T_ref, T_now);
  strain_of(ctx).bind(tensor2{}, shear(0.001));
  ctx.update();
  EXPECT_EQ(system_of(ctx).iterations(), 0);
  expect_pinned(dS, 99345.87000000001, 606.91327889575791, "elastic dS/deps");
  ctx.commit();
  strain_of(ctx).bind(shear(0.001), shear(0.4));
  ctx.update();
  EXPECT_EQ(system_of(ctx).iterations(), 1) << "linear hardening: one Newton update";
  expect_pinned(ctx.get<T>("plastic", "dlambda"), 0.047830850434946337, "dlambda");
  expect_pinned(ctx.get<tensor2>("j2", "stress"), 420.81152070608812, 82.466257754619008, "stress");
  expect_pinned(dS, 95178.926025453111, 584.87492282803078, "plastic dS/deps");
  expect_pinned(dS_dT, -0.075001499999999999, 0.0086604272429251436, "plastic dS/dT");
  ctx.update_property("j2", "stress");
  EXPECT_EQ(system_of(ctx).iterations(), 1);
  expect_pinned(ctx.get<tensor2>("j2", "stress"), 420.81152070608812, 82.466257754619008, "stress by update_property");
}

TEST(EngineLockIn, J2SplitOverTwoNodesFoldsLikeTheReturnNode) {
  ctx_type ctx;
  bm::j2_system_build(K, G, sigma_0, H)(ctx);
  ctx.finalize();
  auto const &dS{ctx.derivative<tensor4>("j2", "stress", "strain", "strain")};
  strain_of(ctx).bind(tensor2{}, shear(0.4));
  ctx.update();
  EXPECT_EQ(system_of(ctx).iterations(), 1);
  expect_pinned(ctx.get<T>("plastic", "dlambda"), 0.047830850434946337, "dlambda");
  expect_pinned(ctx.get<tensor2>("j2", "stress"), 443.31197070608812, 83.150094396197531, "stress");
  expect_pinned(dS, 95178.926025453111, 584.87492282803078, "dS/deps");
  expect_pinned(ctx.get<tensor2>("flow", "plastic_strain"), 0.17843492780753917, 0.058580588764498689, "plastic strain");
}

TEST(EngineLockIn, ATensorUnknownPerMethod) {
  struct pinned {
    char const *method;
    int iterations;
    T x_sum, x_norm, d_sum, d_norm;
  };
  for (auto const &[method, iterations, x_sum, x_norm, d_sum, d_norm] :
       {pinned{"newton", 5, 1.0067493696231931, 0.07766991459596706, 274.07503853670448, 1.9240629915378393},
        pinned{"newton_fd", 5, 1.0067493696231931, 0.07766991459596706, 274.07503853670448, 1.9240629915378393},
        pinned{"picard", 34, 1.00674936961338, 0.077669914595209999, 274.07503853737626, 1.9240629915417771}}) {
    auto ctx{tensor_system(method)};
    auto const &dX{ctx->derivative<tensor4>("solver", "X", "strain", "strain")};
    strain_of(*ctx).bind(tensor2{}, eps0);
    ctx->update();
    EXPECT_EQ(system_of(*ctx, "solver").iterations(), iterations) << method;
    expect_pinned(ctx->get<tensor2>("solver", "X"), x_sum, x_norm, method);
    expect_pinned(dX, d_sum, d_norm, method);
    EXPECT_TRUE(nm::check_partials(*ctx, "rows").empty()) << method;
  }
}

TEST(EngineLockIn, ConstantFoldingDecisionsAndReruns) {
  ctx_type ctx;
  ctx.verify_constants(false); // counts the calls
  param_type p;
  p.insert<std::string>("name", "load");
  auto &load{ctx.create<nm::external_scalar_source<policy>>(p)};
  auto &a{make_counted(ctx, "a", 2)};
  auto &b{make_counted(ctx, "b", 3, "a")};
  auto &v{make_counted(ctx, "v", 5, "load", "state")};
  auto &w{make_counted(ctx, "w", 7, "v")};
  ctx.finalize();
  std::string constants;
  for (auto const &n : ctx.graph().nodes)
    if (n.constant)
      constants += key(n.property) + " ";
  EXPECT_EQ(constants, "a::value b::value ");
  load.bind(0, 1);
  for (int i{0}; i < 3; ++i)
    ctx.update();
  EXPECT_EQ((std::vector{a.calls, b.calls, v.calls, w.calls}), (std::vector{1, 1, 3, 3}));
  ctx.get_mutable<T>("load", "state") = 2; // bumps the revision
  ctx.update();
  EXPECT_EQ((std::vector{a.calls, b.calls, v.calls, w.calls}), (std::vector{2, 2, 4, 4})) << "a write outside the graph";
  ctx.fold_constants(false);
  ctx.update();
  ctx.update();
  EXPECT_EQ((std::vector{a.calls, b.calls, v.calls, w.calls}), (std::vector{4, 4, 6, 6}));
  ctx.fold_constants(true);
  ctx.update();
  ctx.update();
  EXPECT_EQ((std::vector{a.calls, b.calls, v.calls, w.calls}), (std::vector{5, 5, 8, 8})) << "the constants once more";
  EXPECT_EQ(ctx.get<T>("w", "value"), 70);
}

TEST(EngineLockIn, RestoreAndRevertAfterAFailedSolve) {
  ctx_type ctx;
  bm::j2_return_build(K, G, sigma_0, H)(ctx);
  ctx.finalize();
  auto const kappa{[&] { return ctx.get<T>("j2", "equivalent_plastic_strain"); }};
  strain_of(ctx).bind(tensor2{}, shear(0.2));
  ctx.update();
  ctx.commit();
  T const kappa_1{kappa()};
  auto const cp{ctx.checkpoint()};
  strain_of(ctx).bind(shear(0.2), shear(0.4));
  ctx.update();
  ctx.commit();
  T const kappa_2{kappa()};
  tensor2 const stress_2{ctx.get<tensor2>("j2", "stress")};
  expect_pinned(kappa_1, 0.0036027728725805831, "kappa 1");
  expect_pinned(kappa_2, 0.047830850434946358, "kappa 2");

  ctx.restore(cp);
  EXPECT_EQ(kappa(), kappa_1);
  strain_of(ctx).bind(shear(0.2), shear(0.4));
  ctx.update();
  EXPECT_EQ(kappa(), kappa_2);
  EXPECT_EQ(tmech::norm(tensor2{ctx.get<tensor2>("j2", "stress") - stress_2}), 0);
  EXPECT_EQ(system_of(ctx).iterations(), 1);
  ctx.commit();

  system_of(ctx).set_parameter<int>("max_iter", 0);
  strain_of(ctx).bind(shear(0.4), shear(0.6));
  EXPECT_THROW(ctx.update(), nm::cutback_error);
  EXPECT_THROW(ctx.commit(), std::logic_error);
  EXPECT_THROW(ctx.update(), std::logic_error);
  EXPECT_THROW({ [[maybe_unused]] auto const failed{ctx.checkpoint()}; }, std::logic_error);
  ctx.revert();
  EXPECT_EQ(kappa(), kappa_2);
  EXPECT_EQ(tmech::norm(tensor2{ctx.get<tensor2>("strain", "strain") - shear(0.4)}), 0) << "the bound strain is reverted too";
  system_of(ctx).set_parameter<int>("max_iter", 50);
  strain_of(ctx).bind(shear(0.4), shear(0.6));
  ctx.update();
  EXPECT_EQ(system_of(ctx).iterations(), 1);
  expect_pinned(kappa(), 0.092058927997312093, "kappa 3");
}
