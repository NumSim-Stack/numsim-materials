# numsim-materials

Property-graph material framework for FEM simulations. C++23, header-only.

A constitutive model is assembled at run time from small, independently testable
materials wired together by name. Swapping a linear hardening law for an
exponential one, or a J2 return map for Drucker-Prager, is an edit to a JSON
deck rather than a recompile — and the assembled model runs as a UMAT in
Abaqus or CalculiX.

```json
{"materials": [
  {"type": "linear_isotropic_hardening", "name": "hard", "source": "j2", "K": 1000.0},
  {"type": "local_newton", "name": "solver", "max_iter": 50, "tolerance": 1e-10},
  {"type": "j2_plasticity", "name": "j2", "strain_source": "stepper",
   "hardening_source": "hard", "solver_source": "solver",
   "K": 166666.7, "G": 76923.1, "sigma_0": 200.0}
]}
```

`K` is the bulk modulus on `j2_plasticity` and the hardening modulus on
`linear_isotropic_hardening`. That collision is tracked in
[#73](https://github.com/NumSim-Stack/numsim-materials/issues/73).

## Documentation

| | |
|---|---|
| [docs/plugins.md](docs/plugins.md) | Material plugins: build a material into a shared library, load it into a running program |
| [docs/history_report.md](docs/history_report.md) | Run custom loading histories, inspect state and restart a material point |
| [docs/plasticity.md](docs/plasticity.md) | Using the plasticity materials: parameters, wiring, worked decks |
| [docs/plasticity-theory.md](docs/plasticity-theory.md) | J2 and Drucker-Prager from kinematics to the consistent tangent |
| [docs/mean_field.md](docs/mean_field.md) | Composites: phase nodes, tangent homogenisation, strain localisation, the self-consistent and nonlinear fixed points |
| [docs/derivatives.md](docs/derivatives.md) | Derivatives through the graph: `derivative<R>()`, declared partials, plans and kernels, residual systems, checks, cost |
| [docs/scs-newton.md](docs/scs-newton.md) | SCS mathematics: polarization gradient, complete Jacobian, Newton update, graph chain rule, and implicit sensitivities |
| [docs/finite-strain.md](docs/finite-strain.md) | The finite-strain chains: Eulerian Hencky (ln V, push-forward) for isotropic laws, Lagrangian Seth–Hill strains ((C^{m/2} − I)/m, pull-back) for anisotropic ones, and what the user must ensure: stress and tangent from one node |

## Architecture

Everything is a material — solvers, postprocessors and constitutive models all
share the same base class and participate in a property dependency graph.

```
material_context (facade)
├── object_store      — creation & lifetime management
├── property_engine   — topological sort & execution
└── materials         — scalar_stepper, linear_elasticity, j2_plasticity, ...
```

**Core API** (a step-by-step guide: [docs/writing_a_material.md](docs/writing_a_material.md)):
- `add_output<T>("name")`, `add_history_output<T>("name")` — produce a property
- `add_input<T>(source, prop, EdgeKind)` — consume a property (wired at `finalize()`)
- `add_callback(&callback, outputs...)` — one callback filling a group of outputs (references, pointers, null
  skipped, or ranges of pointers); the handle declares what it reads, and order and constness follow:
  - `.reads(inputs and own outputs...)` — runs after their sources and the callbacks of those outputs; computed
    once while every read is constant (`set_parameter()` and `get_mutable()` recompute the constants)
  - `.reads()` — the parameters alone; `.reads_all_inputs()` — every input the material has at `finalize()`
  - `.stateful()` — keeps state of its own or acts outside its outputs: runs on every update
  - `.on_demand(further outputs...)` — filled only while a node reads them; the callback asks `is_read(output)`
  - `.drives(local inputs...)` — reruns their source callbacks (a solver): runs after what those read
  - `.converges(residual, "tolerance", "max_passes")` — a fixed point over local edges, `residual` one of the
    callback's outputs and the other two parameter keys: `update()` reruns the callbacks between the local edge
    and `residual` until it converges, and throws `cutback_error` after `max_passes`
- Debug checks (CMake option `NUMSIM_MATERIALS_DEBUG_CHECKS`, on except in release configurations) rerun the
  constants and throw when one changes (`ctx.verify_constants(bool)`), and throw when a callback reads an input
  it did not declare (`ctx.check_reads(bool)`); `ctx.is_constant("mat", "prop")`
- Deprecated: a callback passed to `add_output`, `constant_output`, `written_by`, `runs_after`, `.constant()`
- `ctx.update()` — execute all properties in topological order (the constant ones until they have run)
- `ctx.update_property("mat", "prop")` — selective upstream update
- `ctx.commit()` / `ctx.revert()` — timestep history management; after an update threw, the context refuses
  `update()` and `commit()` until `revert()`
- `ctx.save_state("checkpoint.bin")` / `ctx.load_state(...)` — binary checkpoint/restart of the history,
  keyed by property: it restores into a context created in any order and refuses one with other properties
- `ctx.fold_constants(false)` — run the constant callbacks on every update too (a reference run)

`commit()` and `revert()` belong to the driver. Materials and solvers never call
them.

## Plasticity

Small-strain rate-independent plasticity with a consistent (algorithmic)
tangent. The return map, the yield surface and the hardening law are separate
materials, so a hardening law is written once and reused by every return map.

| Type | |
|---|---|
| `j2_plasticity` | von Mises radial return, closed-form consistent tangent |
| `j2_rk_plasticity` | J2 integrated with a Runge-Kutta tableau (explicit or DIRK) |
| `drucker_prager_plasticity` | Non-associated Drucker-Prager with an apex return |
| `j2_kinematic_plasticity` | J2 with Armstrong-Frederick kinematic hardening, a coupled return map on `vector_newton` |
| `linear_isotropic_hardening` | `σ_y = σ_0 + K·κ` |
| `exponential_isotropic_hardening` | `σ_y = σ_0 + K_inf·(1 − e^(−δκ))` |
| `local_newton` | Scalar Newton solver used by the return maps |
| `vector_newton` | Coupled multi-unknown Newton, for tensor-valued unknowns |
| `backward_euler` | Graph-driven time integration |

See [docs/plasticity-theory.md](docs/plasticity-theory.md) for the derivations,
including why the tangent collapses to the `4G²` form and when it does not.

## Running as a UMAT

The assembled graph can be driven from Abaqus or CalculiX through the standard
`UMAT` interface. One `material_context` is built per thread; the evaluator
itself is stateless, and history properties are mapped to and from `STATEV`
automatically.

```cpp
#include <numsim-materials/umat/umat_interface.h>

// Defines extern "C" umat_(...) for the Abaqus/CalculiX UMAT signature.
NUMSIM_MATERIALS_DEFINE_UMAT(policy)
```

CalculiX additionally offers a native external-behaviour hook, which takes PK2
stress and `∂S/∂E` rather than the UMAT convention:

```cpp
#include <numsim-materials/umat/calculix_interface.h>

NUMSIM_MATERIALS_DEFINE_CALCULIX_BEHAVIOUR(policy, my_behaviour, "MYMODEL")
```

The model itself is described by a JSON deck named from the Abaqus `*MATERIAL`
name, so one compiled shared library serves every model in the deck. Both
headers document their conventions — tensor ordering, the engineering-shear
`STATEV` convention, time rebasing and cutback signalling — at the top of the
file.

Small-strain materials are valid for large rotation with small strain. Finite
strain is available for C++ hosts (FFT homogenisation, for one): an
`external_deformation_gradient_source` publishes F at t_n and t_{n+1}
(`deformation_gradient`); a `deformation_gradient_kinematics` reading it
produces `inverse` (F^-1) and `determinant` (det F) of the new F, so models
share them instead of each inverting F; the
hyperelastic models `saint_venant_kirchhoff` and `neo_hooke` publish the first
Piola-Kirchhoff stress as `stress` and dP/dF as `tangent`, and
`material_point_evaluator` evaluates them through
`evaluate_deformation_gradient()` (config `deformation_gradient_source`
instead of `strain_source`; `stress()` and `tangent()` are references to
the graph's properties).
For a registered stateless hyperelastic model in a three-dimensional solid,
the Abaqus UMAT reads `DFGRD0/DFGRD1` and returns Cauchy stress and the
total-form Jacobian. The native CalculiX entry point reads `XOKL/XKL` in
`NLGEOM` and returns PK2 stress with its Green–Lagrange tangent. Use these
finite-strain modes with mechanical deformation and a compressible law.
The host-specific ABI tests invoke both exported symbols and compare with
a directly evaluated generated Neo-Hooke law.

On Linux, set CMake's `NUMSIM_MATERIALS_CCX` to an external-behaviour-enabled
CalculiX executable to add the single-element native integration test.
Build the `calculix_generated_neo_hooke` target and run
`ctest --output-on-failure -R '^calculix_generated_neo_hooke$'`.

## Material catalogue

The types registered by `register_default_materials<policy>()`.

**Elasticity and stress** — `linear_elasticity`, `linear_stress`,
`isotropic_tangent`, `weighted_sum`

**Composites** (see [docs/mean_field.md](docs/mean_field.md)) — `phase`, `mean_field_composite_global`
(kernels voigt, reuss, hill, dilute, mori_tanaka, self_consistent), `mean_field_strain`, `mean_field_composite_local_linear`, `mean_field_composite_local_nonlinear`, `short_fibre_composite`;
`eshelby_sphere` / `_cylinder` / `_spheroid` / `_ellipsoid`, `depolarisation_sphere` / `_cylinder` /
`_spheroid` / `_ellipsoid`, `poisson_ratio_from_moduli`, `isotropic_moduli`

**Hyperelasticity (finite strain)** — `saint_venant_kirchhoff`, `neo_hooke`
(driven by `external_deformation_gradient_source`), `deformation_gradient_kinematics`
(F^-1 and det F, shared by `neo_hooke` and `kirchhoff_to_first_piola`)

**Plasticity** — `j2_plasticity`, `j2_rk_plasticity`,
`drucker_prager_plasticity`, `j2_kinematic_plasticity`,
`linear_isotropic_hardening`, `exponential_isotropic_hardening`

**Damage** — `isotropic_damage`, `linear_damage_law`, `exponential_damage_law`,
`strain_threshold_yield`, `von_mises_state_function`,
`strain_energy_state_function`, `vector_strain_state_function`

**Chemistry** — `curing_rate`, `autocatalytic_reaction`

**Solvers** — `local_newton`, `vector_newton`, `backward_euler`

**Drivers and scalars** — `scalar_stepper`, `tensor_component_stepper_rank1`,
`tensor_component_stepper_rank2`, `constant_scalar`, `props_scalar`,
`scalar_identity_weight`, `scalar_complement_weight`

**Postprocessing** — `property_console_logger` and `property_plot` (not
factory-registered; Qt6 optional for the latter)

**Derivative check** — `ctx.check_derivative(parameters)`: name the output, the
input and the analytical derivative; the graph perturbs the input along the
directions of its history codec and evaluates as a host does (revert the
callbacks' histories, set the input, `update()`). See `docs/writing_a_material.md` §5.

## JSON-driven configuration

```cpp
#include <numsim-materials/io/json_material_factory.h>
#include <numsim-materials/default_materials.h>

numsim::materials::register_default_materials<policy>();

auto json = nlohmann::json::parse(R"({
  "materials": [
    {"type": "tensor_component_stepper_rank2", "name": "stepper", "increment": 0.001, "indices": [0, 0]},
    {"type": "linear_elasticity", "name": "elastic", "strain_producer_name": "stepper", "K": 166.67, "G": 76.92}
  ]
})");

for (auto& mat : json["materials"])
  numsim::materials::create_from_json(ctx, mat);
```

Material names must be unique: they are what input wires, material references
and property lookups resolve against.

## Build

```bash
cmake -B build -DCMAKE_CXX_COMPILER=g++-14
cmake --build build -j$(nproc)
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `NUMSIM_MATERIALS_BUILD_TESTS` | ON if top level | GTest suite; every test also runs under ASan+UBSan (`NUMSIM_SANITIZER_TESTS`) |
| `NUMSIM_MATERIALS_BUILD_EXAMPLES` | ON if top level | Build examples |
| `NUMSIM_MATERIALS_ENABLE_PLOTTING` | OFF | Qt6 + QCustomPlot live plotting |
| `NUMSIM_MATERIALS_BUILD_BENCHMARK` | OFF | Google Benchmark suite in `benchmark/` (needs an installed Google Benchmark) |
| `NUMSIM_MATERIALS_INSTALL` | ON | Install the library and its CMake package |
| `NUMSIM_MATERIALS_NUMSIM_CORE_TAG`, `NUMSIM_MATERIALS_TMECH_TAG` | pinned | numsim-core / tmech versions to fetch |
| `NUMSIM_PREFER_SIBLINGS`, `NUMSIM_DEVEL_DIR` | ON, `..` | use sibling checkouts of dependencies when present |

The old names (`NUMSIM_BUILD_TESTS`, `ENABLE_PLOTTING`, …) are still honoured with a deprecation warning.
Dependencies are resolved by [numsim-cmake](https://github.com/NumSim-Stack/numsim-cmake)'s
`numsim_dependency`: existing target → `FETCHCONTENT_SOURCE_DIR_<NAME>` → sibling checkout →
installed package (tmech must be ≥ 1.2) → fetch of the pinned version.
| `NUMSIM_INSTALL_BUNDLED_DEPS` | ON | Install the fetched header-only dependencies alongside ours |

### Run tests

```bash
cmake -B build -DNUMSIM_MATERIALS_BUILD_TESTS=ON
cmake --build build
cd build && ctest --output-on-failure
```

### Install and consume

```bash
cmake -B build -DCMAKE_INSTALL_PREFIX=/your/prefix
cmake --build build -j$(nproc)
cmake --install build
```

```cmake
find_package(numsim-materials REQUIRED)
target_link_libraries(app PRIVATE numsim-materials::numsim-materials)
```

With the default configuration the fetched header-only dependencies (tmech,
nlohmann/json) are installed alongside our own headers, so the package compiles
without further setup. Set `NUMSIM_INSTALL_BUNDLED_DEPS=OFF` to supply your own
instead — note that tmech must then be recent enough to provide the Mandel
adaptor used by `solvers/unknown_layout.h`.

## Dependencies

- C++23 with `std::expected`: GCC ≥ 14 or Clang ≥ 19
- [numsim-core](https://github.com/NumSim-Stack/numsim-core) — sibling checkout, installed, or fetched at the pinned version.
  C++ material parameter validation needs numsim-core 1.8 or later for `parameter_handler::for_each_key`.
  When using an older sibling or installation, update it or configure a fresh build against the pin.
  The default C++ handler rejects undeclared keys. Ordinary JSON input still warns about unknown keys,
  and material reports reject them.
- [tmech](https://github.com/petlenz/tmech) ≥ 1.2 — tensor library; sibling checkout, installed, or fetched
  (`-DFETCHCONTENT_SOURCE_DIR_TMECH=/path/to/tmech` for another local checkout)
- [nlohmann/json](https://github.com/nlohmann/json) ≥ 3.11 — JSON configuration (installed or fetched)
- Eigen — dense linear algebra for `vector_newton`
- Qt6 + QCustomPlot — for live plotting (optional)

### Run benchmarks

```bash
cmake -B build-bench -DCMAKE_BUILD_TYPE=Release -DNUMSIM_MATERIALS_BUILD_BENCHMARK=ON -DNUMSIM_MATERIALS_BUILD_TESTS=OFF
cmake --build build-bench --target numsim_materials_benchmark
build-bench/benchmark/numsim_materials_benchmark --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
```

`material_point` updates one context per iteration (shipped J2, J2 as a residual system with and without a
thermal eigenstrain, the stress as a separate node; elastic and plastic). `step_kernel`, `seed_kernel` and
`scalar_fold` time the chain-rule kernels of a derivative plan per rank combination. Built with `-O3 -march=native`,
so the binary runs only on CPUs with the instruction set of the build machine. CI only compiles the suite.

## Structure

```
include/numsim-materials/
├── core/              — material_base, material_context, property_engine, traits
├── materials/         — constitutive models, steppers, weights
├── solvers/           — local_newton, vector_newton, backward_euler, rk_integrator
├── umat/              — Abaqus/CalculiX UMAT layer, STATEV mapping, JSON models
├── postprocessing/    — logging, plotting
├── io/                — json_parameter_converter, json_material_factory
└── default_materials.h — factory registration + macros
```

Generated finite-strain laws may advertise scalar `strain_energy` (energy per
reference volume, in the law's stress units). Record it through the report's
**top-level** `"record": {"energy": "law::strain_energy"}` mapping. It is sampled
with stress on every initial/load/cyclic row; failed steps and nonfinite energy
produce NaN rather than a stale accepted value. No stress integration is used.
`graph.json` exposes `outputs.strain_energy.supported` per material; supported
outputs also provide the property address, role, convention and unit convention.
Older plugins remain usable without requesting this column and explicitly report
unsupported energy. HTML graph tables include availability and the convention.

The report reserves scalar property name `strain_energy` for this reference-volume
convention. Material authors using that name must honor it; the graph metadata
uses this reserved property-name contract, since runtime properties carry no
physical-unit descriptors. Consumers of generated plugins
should additionally verify the compiler manifest's role and convention fields.
