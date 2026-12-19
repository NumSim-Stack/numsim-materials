#include <benchmark/benchmark.h>
#include "numsim-materials/core/traits.h"
#include "numsim-materials/core/elastic_constants.h"
#include "numsim-materials/mean_field/kernel_registry.h"

namespace {
namespace nm = numsim::materials;
namespace mf = nm::mean_field;
using policy = nm::material_policy_default;
using parameters = policy::ParameterHandler;
using spec = nm::object_spec<parameters>;
using tensor4 = tmech::tensor<double, 3, 4>;

tensor4 stiffness(double E) {
  return nm::isotropic_stiffness<double, 3>(nm::bulk_modulus(E, 0.3), nm::shear_modulus(E, 0.3));
}

// First solve after binding. Exclude creation, quadrature setup and destruction.
void scs_first(benchmark::State& state) {
  auto const matrix = stiffness(3000);
  auto const inclusion = stiffness(200000);
  std::vector<mf::phase_view<double>> phases{{0.7, &matrix, nullptr}, {0.3, &inclusion, nullptr}};
  std::vector<tensor4> A(2);
  parameters p;
  p.insert<int>("max_iterations", 500);
  p.insert<std::string>("method", state.range(2) ? "newton" : "picard");
  spec shape{"sphere", {}};
  if (state.range(0) > 1) {
    shape.type = "spheroid";
    shape.parameters.insert<double>("aspect_ratio", static_cast<double>(state.range(0)));
  }
  p.insert<std::map<std::string, spec>>("shapes", {{"matrix", {"sphere", {}}}, {"inclusion", shape}});
  if (state.range(1)) p.insert<std::string>("reference", "isotropised");
  for (auto _ : state) {
    state.PauseTiming();
    auto kernel = mf::kernel_registry<policy>::instance().make(spec{"self_consistent", p});
    kernel->bind({"matrix", "inclusion"});
    state.ResumeTiming();
    kernel->concentrations(phases, A);
    benchmark::DoNotOptimize(A.data());
    benchmark::ClobberMemory();
    state.PauseTiming();
    kernel.reset();
    state.ResumeTiming();
  }
  tensor4 const C = 0.7 * tmech::dcontract(matrix, A[0]) + 0.3 * tmech::dcontract(inclusion, A[1]);
  state.counters["C1111"] = C(0, 0, 0, 0);
}
BENCHMARK(scs_first)
    ->ArgsProduct({{1, 20, 100}, {0, 1}, {0, 1}})
    ->ArgNames({"ratio", "isotropised", "newton"})
    ->Unit(benchmark::kMicrosecond);

void scs_hill(benchmark::State& state) {
  auto const C = stiffness(3000);
  auto const rule = nm::polarisation::lebedev<double>({1, 1, 1}, tmech::tensor<double, 3, 2>{tmech::eye<double, 3, 2>()},
                                                     static_cast<std::size_t>(state.range(0)));
  tensor4 P;
  auto derivative = std::make_unique<tmech::tensor<double, 3, 8>>();
  for (auto _ : state) {
    if (state.range(1)) {
      nm::polarisation::hill_with_derivative_into<double>(rule, C, P, *derivative);
      benchmark::DoNotOptimize(derivative->raw_data());
    } else {
      P = nm::polarisation::hill<double>(rule, C);
    }
    benchmark::DoNotOptimize(P.raw_data());
    benchmark::ClobberMemory();
  }
}
BENCHMARK(scs_hill)->ArgsProduct({{41, 77}, {0, 1}})->Unit(benchmark::kMicrosecond);
} // namespace
