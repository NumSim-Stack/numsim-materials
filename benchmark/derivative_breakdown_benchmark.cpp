// Where the time of a derivative through a residual system goes: the J2 return node of j2_residual_system.h with
// and without dsigma/deps requested, the rank-4 partial its callback builds, and the plan build in derivative().
// Arg 0: elastic, 1: plastic.
#include "j2_residual_system.h"

#include <benchmark/benchmark.h>

#include <cmath>
#include <cstdint>
#include <optional>

namespace {

namespace nm = numsim::materials;
namespace bm = numsim::materials::benchmark;
using policy = bm::system_policy;
using context = bm::system_context;
using t2 = tmech::tensor<double, 3, 2>;
using t4 = tmech::tensor<double, 3, 4>;

constexpr double K{166.67}, G{76.92}, sigma_0{50.0}, H{1000.0};

/// Shear-dominated; 0.001 stays elastic, 0.4 yields.
t2 strain_of(std::int64_t plastic) {
  double const g{plastic ? 0.4 : 0.001};
  t2 e;
  e(0, 1) = e(1, 0) = g;
  e(0, 0) = 0.3 * g;
  e(2, 2) = -0.1 * g;
  return e;
}

/// One update() of the return node: the solve alone, or the solve with dsigma/deps.
void update(benchmark::State &state, bool derivative) {
  context ctx;
  bm::j2_return_build(K, G, sigma_0, H)(ctx);
  ctx.finalize();
  if (derivative) {
    [[maybe_unused]] auto const &d{ctx.derivative<t4>("j2", "stress", "strain", "strain")};
  }
  auto &strain{dynamic_cast<nm::external_strain_source<policy> &>(*ctx.find("strain"))};
  t2 const eps{strain_of(state.range(0))}, zero{};
  for (auto _ : state) {
    strain.bind(zero, eps);
    ctx.update();
    benchmark::ClobberMemory();
  }
  state.SetLabel(state.range(0) ? "plastic" : "elastic");
}

/// The rank-4 partial dsigma/deps at fixed dlambda, as j2_return::fill_partials() builds it.
void stress_partial(benchmark::State &state) {
  t4 const C{nm::plasticity_detail::make_isotropic_tangent<double, 3>(K, G)};
  t2 const eps{strain_of(state.range(0))};
  bool const plastic{state.range(0) != 0};
  t2 const s{2 * G * tmech::dev(eps)};
  double const q{std::sqrt(1.5 * tmech::dcontract(s, s))}, dl{1e-3};
  t2 const N{(1.5 / q) * s};
  for (auto _ : state) {
    double const a{plastic ? 6 * G * G * dl / q : 0.0};
    t4 ds{plastic ? t4{C - a * nm::dev_projector<double, 3>() + (2 * a / 3) * tmech::otimes(N, N)} : C};
    benchmark::DoNotOptimize(ds);
  }
  state.SetLabel(state.range(0) ? "plastic" : "elastic");
}

/// derivative() on a finalized context: graph walk, rank checks, buffers, kernel choice.
void plan_build(benchmark::State &state) {
  std::optional<context> ctx;
  for (auto _ : state) {
    state.PauseTiming();
    ctx.reset();
    ctx.emplace();
    bm::j2_return_build(K, G, sigma_0, H)(*ctx);
    ctx->finalize();
    state.ResumeTiming();
    [[maybe_unused]] auto const &d{ctx->derivative<t4>("j2", "stress", "strain", "strain")};
    benchmark::ClobberMemory();
  }
  state.PauseTiming();
  ctx.reset();
  state.ResumeTiming();
}

} // namespace

BENCHMARK_CAPTURE(update, solve_only, false)->Arg(0)->Arg(1);
BENCHMARK_CAPTURE(update, solve_and_dsigma_deps, true)->Arg(0)->Arg(1);
BENCHMARK(stress_partial)->Arg(0)->Arg(1);
BENCHMARK(plan_build);
