# Material-point histories

Build with `NUMSIM_MATERIALS_BUILD_REPORTS=ON` and run
`build/reports/material_report --history request.json > result.json`.
This mode writes one JSON document to stdout. The existing two-path report
command still writes its CSV and JSON files. It logs applied defaults once per
material to stderr and lists them in `resolved.json`. History runs include the
same `defaulted_parameters` map in their JSON result, including after a
numerical failure. The built-in `property_console_logger` is incompatible with
history mode. Plugins used here must also leave stdout for the result.

## Small-strain J₂ example

Save the following as `request.json`. This point undergoes prescribed shear,
unloading and reversal.

```json
{
  "schema_version": 1,
  "control": "strain",
  "units": {"time": "s", "strain": "1", "stress": "MPa"},
  "model": {"materials": [
    {"type": "external_strain_source", "name": "strain"},
    {"type": "local_newton", "name": "solver"},
    {"type": "linear_isotropic_hardening", "name": "hardening", "source": "j2", "K": 500},
    {"type": "j2_plasticity", "name": "j2", "strain_source": "strain",
     "solver_source": "solver", "hardening_source": "hardening",
     "K": 5000, "G": 2000, "sigma_0": 10}
  ]},
  "point": {"strain_source": "strain", "stress_source": "j2"},
  "steps": [
    {"time": 1, "value": [0, 0, 0, 0.008, 0, 0]},
    {"time": 2, "value": [0, 0, 0, 0.006, 0, 0]},
    {"time": 3, "value": [0, 0, 0, -0.008, 0, 0]}
  ],
  "max_cutbacks": 2
}
```

With `control` set to `stress`, supply six target stresses. Native histories
use the material-point driver and its optional point settings such as
`max_iter` and `tolerance`. Components follow 11, 22, 33,
12, 13, 23. Strain shears are tensor components. Tangent columns differentiate
stress with respect to these same components. The caller must supply
consistent units for time, loads and material parameters. The report echoes
the labels without conversion. Strain is dimensionless (`"1"`).

## Mixed control

Set `control` to `mixed` and supply a top-level `stress_components` array
with one to five distinct names from `"11"`, `"22"`, `"33"`, `"12"`,
`"13"` and `"23"`. Each step's `value` still has six entries in that
component order. Entries named in `stress_components` prescribe stress
in the listed stress unit. The other entries prescribe strain. Use the same
ordered `stress_components` array when restarting a mixed history.

The following request prescribes axial strain with all transverse and shear
stresses held at zero. The J₂ model above can also run under mixed control.

```json
{
  "schema_version": 1,
  "control": "mixed",
  "stress_components": ["22", "33", "12", "13", "23"],
  "units": {"time": "s", "strain": "1", "stress": "MPa"},
  "model": {"materials": [
    {"type": "external_strain_source", "name": "strain"},
    {"type": "linear_elasticity", "name": "elastic", "strain_producer_name": "strain",
     "K": 5000, "G": 2000}
  ]},
  "point": {"strain_source": "strain", "stress_source": "elastic"},
  "steps": [{"time": 1, "value": [0.002, 0, 0, 0, 0, 0]}]
}
```

## Small-strain isotropic damage

The native damage history uses a local, rate-independent model. The von Mises
equivalent strain is $\sqrt{(2/3)\,\mathrm{dev}(\varepsilon):\mathrm{dev}(\varepsilon)}$.
The accepted threshold history $\kappa$ starts at $\kappa_0$ and advances
to the maximum of its previous value and the current equivalent strain.
Damage $d$ is zero through $\kappa_0$ and follows
$\min(d_{\max}, 1 - (\kappa_0/\kappa) \exp[\beta(\kappa_0-\kappa)])$ above it.
The stress is $(1-d)\sigma_{\mathrm{elastic}}$.

```json
{
  "schema_version": 1,
  "control": "strain",
  "units": {"time": "s", "strain": "1", "stress": "MPa"},
  "model": {"materials": [
    {"type": "external_strain_source", "name": "strain"},
    {"type": "von_mises_state_function", "name": "state", "strain_source": "strain"},
    {"type": "strain_threshold_yield", "name": "yield", "state_source": "state", "kappa_critical": 0.002},
    {"type": "exponential_damage_law", "name": "law", "yield_source": "yield",
     "kappa_0": 0.002, "beta": 300, "d_max": 0.95},
    {"type": "linear_elasticity", "name": "elastic", "strain_producer_name": "strain", "K": 5000, "G": 2000},
    {"type": "isotropic_damage", "name": "damaged", "elastic_source": "elastic",
     "damage_source": "law", "state_source": "state", "yield_source": "yield"}
  ]},
  "point": {"strain_source": "strain", "stress_source": "damaged",
            "stress_property": "damaged_stress", "tangent_property": "damaged_tangent"},
  "steps": [
    {"time": 1, "value": [0, 0, 0, 0.001, 0, 0]},
    {"time": 2, "value": [0, 0, 0, 0.004, 0, 0]},
    {"time": 3, "value": [0, 0, 0, 0.002, 0, 0]}
  ]
}
```

Use positive elastic moduli and matching values for `kappa_critical` and
`kappa_0`. Set `d_max` strictly between zero and one. An initial
`yield::kappa` must be at least `kappa_0`. Accepted rows report dimensionless
`state.damage`, `state.kappa` and `state.equivalent_strain`. The optional
`dissipation` is the accepted increment $Y_{\mathrm{end}}\,\Delta d$, where
$Y = \varepsilon:\sigma_{\mathrm{elastic}}/2$ is the undamaged elastic
energy density. Rows also include `energy` for the stored energy density
$(1-d)Y$ and `active` for whether damage increased in that increment.
Energy and dissipation use the supplied stress unit.

The graph accumulates the small-strain stress tangent at fixed prior history.
Unloading uses the current degraded elastic stiffness. The stress derivative
changes branch at damage initiation, reloading past the old maximum and the
cap. Stress and mixed control can encounter multiple equilibria or loss of
convergence in softening. Use strain control to trace a softening branch.
This material-point model has no spatial regularization or intrinsic length.
Structural use with strain softening requires separate mesh-sensitivity and
localization assessment.

## Generated scalar laws

Compile the generated point header into a [trusted plugin](plugins.md).
The [test fixtures](../tests/plugins/history_fixture/README.md) show how to generate
the headers. With tests enabled, build the `report_plugin_history` target
and place this request beside the plugin, adjusting its filename for the platform.
Plugin paths resolve relative to the request. Loading a plugin executes native
code. Only run requests and binaries from trusted sources.

```json
{
  "schema_version": 1,
  "control": "scalar_strain",
  "units": {"time": "s", "strain": "1", "stress": "Pa"},
  "plugins": ["libreport_plugin_history.so"],
  "model": {"materials": [
    {"type": "external_scalar_source", "name": "strain"},
    {"type": "external_scalar_source", "name": "time"},
    {"type": "history_relaxation", "name": "law"}
  ]},
  "point": {"strain_source": "strain", "time_source": "time",
            "stress_source": "law", "state": {"q": "law::q"}},
  "initial_history": {"law::q": 0.1},
  "steps": [{"time": 0.5, "value": [0.5]}, {"time": 1.5, "value": [1.25]}],
  "outputs": ["state", "tangent"]
}
```

Supply one strain per time. Map each state label to a scalar history property.
The stress property defaults to `stress`. Set `point.tangent` to false for
a law without a generated derivative. Set `point.iterations` to a qualified
scalar output name when the law publishes its iteration count. Likewise,
`point.yield` and `point.dissipation` map to scalar diagnostic outputs.
Omitting tangent from `outputs` skips derivative registration.

## Finite-strain hyperelastic laws

Use `deformation` for prescribed deformation gradients. Each step supplies
the nine components of the absolute deformation gradient F in the order
11, 22, 33, 12, 13, 23, 21, 31, 32. The reference starts at the identity.
The determinant of each deformation gradient evaluated by the driver must
be positive and finite.

MatLaw 1 generates a material with `stress` (first Piola–Kirchhoff stress P),
`tangent` (dP/dF), and `strain_energy` (energy per reference volume) from an
energy law. Build its header as a plugin using the same toolchain as the report.
The history point reads the `stress` and `tangent` properties from the same
material.
The example uses the Neo-Hooke material from the `report_plugin_history` test
target.

```json
{
  "schema_version": 1,
  "control": "deformation",
  "plugins": ["libreport_plugin_history.so"],
  "units": {"time": "s", "strain": "1", "stress": "MPa"},
  "model": {"materials": [
    {"type": "external_deformation_gradient_source", "name": "F"},
    {"type": "matlaw_NeoHooke", "name": "law", "deformation_gradient_source": "F",
     "p_mu": 4, "p_lambda": 7.5}
  ]},
  "point": {"deformation_gradient_source": "F", "stress_source": "law"},
  "steps": [
    {"time": 1, "value": [1.1, 1, 1, 0, 0, 0, 0, 0, 0]},
    {"time": 2, "value": [1.1, 1, 1, 0.1, 0, 0, 0, 0, 0]}
  ]
}
```

For `mixed_deformation`, supply `stress_components` with one to eight distinct
names from the nine above. Each step's `value` supplies target P in those slots
and absolute F in the other slots. For example, with `["22", "33"]`, the value
`[1.1, 0, 0, 0, 0, 0, 0, 0, 0]` prescribes an axial stretch and zero transverse
P. The reference target in every stress-controlled slot is zero. Newton uses the
last accepted F for the unknown components at the start of each substep. Keep
enough independent F components prescribed to constrain rigid rotations.

Finite-strain rows store solved F in `strain` and first Piola–Kirchhoff stress
in `stress`, both in the same nine-component order. The optional `tangent`
has rows for P and columns for F, with independent upper and lower shear entries.
Accepted rows also include `second_piola` ($F^{-1}P$), `cauchy`
($PF^T/\det F$), and `energy` when the stress material publishes a scalar
`strain_energy`. Stress and energy density use the supplied stress unit.
The checkpoint carries the prescribed F/P target in `value` and the solved F
in the deformation-gradient source's history.

## Results and restart

Start at time zero at the reference load and the graph's initial state. Optional
`initial_history` overrides named internal history properties. Supply finite
scalars or six-component symmetric tensors. Each time must be strictly
greater than the preceding time. On a numerical failure, `max_cutbacks`
(default 0, maximum 12) allows successive bisections of the entire requested
interval with linear interpolation of each prescribed component. Small-strain
stress and mixed control use Newton iterations from the last accepted strain.
For changes in loading direction near yield, enable cutbacks if the full step fails.

The result includes `schema_version`, `status`, `units`, `steps` and
`checkpoint` for a valid run. Each accepted substep records its endpoint
`time`, original `requested_time`, bisection level `cutbacks`, `strain`,
`stress`, `converged` and `iterations` (outer Newton corrections for tensor histories).
The optional `outputs` list selects diagnostics. All are selected by default,
and unavailable diagnostics are null.

- `state` contains named history components. J₂ includes equivalent plastic
  strain, plastic strain and hardening stress.
- `tangent` is the algorithmic stress derivative for this substep.
- `yield` is von Mises stress minus the current yield strength for J₂.
- `return_map_iterations` counts local Newton iterations, zero for elastic J₂ steps.
- `dissipation` gives the accepted increment for isotropic damage.

Exit 0 means `success`. Exit 1 means `failed` and gives `failed_time` and
`error`. A separate `failed_attempt` records the last attempted substep time,
cutback level, convergence flag and available iterations and trial response.
The failed interval contributes no rows or state changes. Exit 2
means `invalid` with an `error` message. The entire load path is validated
before evaluation.

To continue, copy the returned `checkpoint` unchanged into a new request
using the same model, point, plugins, control and units. Omit `initial_history`
and supply only later steps. The checkpoint holds the accepted time, load,
graph identity and named history including driver inputs. Checkpoint tensors
preserve all nine stored entries, with 21, 31, 32 appended to the six above. Keep the same
plugin binaries for replay. Output selection and cutback policy can change.
