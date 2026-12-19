#include <benchmark/benchmark.h>
#include "../reports/scs_model.h"

namespace {
// The validation case starts each update at Voigt. Exclude graph setup and
// first-use derivative planning, include the final convergence check.
void scs_newton(benchmark::State &state) {
  scs_study::sample const sample{state.range(0) ? "isotropised" : "anisotropic"};
  scs_study::model m(sample, "newton");
  bool const sensitivities = state.range(1) != 0;
  m.ctx.update();
  if (sensitivities)
    (void)m.sensitivity();
  for (auto _ : state) {
    m.ctx.update();
    if (sensitivities) {
      auto const derivative = m.sensitivity();
      benchmark::DoNotOptimize(derivative.raw_data());
    }
    benchmark::ClobberMemory();
  }
  state.counters["updates"] = m.solver->iterations();
  state.counters["C1111"] = m.stiffness()(0, 0, 0, 0);
}
BENCHMARK(scs_newton)->ArgsProduct({{0, 1}, {0, 1}})->ArgNames({"isotropised", "sensitivity"})->Unit(benchmark::kMillisecond);

// Include the first derivative request and any geometry setup it triggers.
void scs_first_newton(benchmark::State &state) {
  scs_study::sample const sample{state.range(0) ? "isotropised" : "anisotropic"};
  for (auto _ : state) {
    state.PauseTiming();
    {
      scs_study::model m(sample, "newton");
      state.ResumeTiming();
      m.ctx.update();
      benchmark::ClobberMemory();
      state.PauseTiming();
    }
    state.ResumeTiming();
  }
}
BENCHMARK(scs_first_newton)->Arg(0)->Arg(1)->ArgName("isotropised")->Unit(benchmark::kMillisecond);
} // namespace
