# Physical checks in material reports

Checks opt into `kind` while keeping the existing expression, case selector and absolute `tolerance` fields. A physical check fails if it has no applicable samples. Choose load cases and tolerances appropriate to the constitutive law.

- `reference_stress` compares `value` with `expected` (default zero) at step zero. Use a stress norm expression to cover all components. Prestressed models can specify a nonzero reference value.
- `volumetric_response` requires `value` to be nondecreasing across an explicitly prescribed dilation case, including the initial state, and requires an overall rise. For small strain use an increasing spherical strain and the mean normal stress. For finite strain prescribe increasing F = lambda I, lambda > 0, and compare the Cauchy mean stress or an explicitly chosen volumetric conjugate stress. This check does not infer a dilation path from the case name.
- `directional_stability` requires `value` to stay above `minimum` (default zero), within absolute tolerance. Supply the incremental work dE:C:dE for small strain or dF:A:dF for first Piola stress with A = dP/dF, for each specified admissible perturbation. Record the required tangent components with the report's existing property recording facility and form the contraction in `value`. The reference state is included. Use a positive `minimum` when strict positivity is required. This is a directional stability check over the chosen directions and recorded states.

Physical checks use every applicable step and absolute values. `where` and `relative` are rejected for these kinds. The existing difference checks retain their loaded-step selection.

```json
{"name": "stress-free reference", "kind": "reference_stress", "case": "dilation",
 "value": "np.sqrt(stress_11**2 + stress_22**2 + stress_33**2 + 2*(stress_12**2 + stress_13**2 + stress_23**2))", "tolerance": 1e-10}
```
