# Derivatives through the graph

This page describes how the graph computes derivatives such as dσ/dε, dP/dF or dσ/dT from partials the
materials declare. See [tensor spaces](tensor-spaces.md) for the projection formulas and
[the self-consistent solve](scs-newton.md) for a rank-four example.

Paths are under `include/numsim-materials/` unless they start with `tests/`, `benchmark/` or `docs/`.

Terms used below:

| term | meaning |
|---|---|
| target | the property differentiated, d target / d seed |
| seed | the property differentiated by |
| partial | d output / d read of one callback, filled by that callback |
| plan | the list of products that turns the partials into d target / d seed |
| D[k][j] | d node k / d seed j inside a plan, a scalar or a tmech tensor |

## 1. What a user asks for

### Requesting a derivative

`material_context::derivative<R>(material, property, seed_material, seed_property)` returns a reference to
d property / d seed (`core/material_context.h`). `R` is the value type or a `tmech::tensor<T, Dim, r>` with
r = 2, 4, 6 or 8 (`core/derivatives.h`). Its rank must be rank(target) + rank(seed), else the call throws
(`core/property_engine.h`). Target and seed must each hold a scalar, a rank-2 or a rank-4 tensor
(`core/derivatives.h`, `core/property_engine.h`).

```cpp
// tests/test_hencky_chain.cpp, in TheDerivativeOfPByFIsThePublishedTangent
auto const &dP{ctx->derivative<tensor4>("hencky", "stress", "F", "deformation_gradient")};
// tests/test_hencky_chain.cpp, in TheDerivativeOfPByTheTemperatureMatchesCentralDifferences
auto const &dP_dT{ctx->derivative<tensor2>("hencky", "stress", "temperature", "state")};
```

`material_point` forwards the same request with "material::property" strings
(`driver/material_point.h`).

Rules of the call:

- Only after `finalize()` (`core/material_context.h`).
- Not from inside a callback: it throws (`core/property_engine.h`; `tests/test_partial_derivatives.cpp`).
- The same (target, seed) pair asked again returns the same reference. Asked as another `R`, it throws
  (`core/property_engine.h`).
- The reference points into a heap-allocated slot the plan owns (`core/property_engine.h`), so it stays
  valid for the life of the context.
- `has_path(...)` tells whether the seed is upstream of the target (`core/material_context.h`,
  `core/property_engine.h`). Without a path the derivative stays zero
  (`tests/test_partial_derivatives.cpp`).

### When the result is filled

- Every `material_context::update()` runs the callbacks and then `differentiate()` (`core/material_context.h`).
  `differentiate()` requests deferred partials for all plans before accumulating any plan.
- On an evaluated context, `fill_now()` reruns callbacks that compute partials inline at the
  held values. Where a callback supplies a separate fill, the engine calls that fill directly.
  If a rerun would invoke a `stateful()` callback, the whole plan waits for the next `update()`
  (`core/property_engine.h`, `tests/test_partial_derivatives.cpp`).
- `update_property()` does not call `differentiate()` (`core/material_context.h`). The derivatives keep the
  values of the last `update()`.
- If accumulation or folding throws, `finish()` sets that plan’s result to NaN. A fill failure or
  an earlier plan failing can leave other slots unchanged. Only use results after success.

## 2. What a material declares

### Partials

A callback declares, after its `reads(...)`, which partials it fills:

```cpp
// materials/neo_hooke.h
base::add_callback(&neo_hooke::update, m_P, m_A).reads(m_F, m_F_inv, m_J).partials(m_P, m_F, m_F_inv, m_J);
base::unsymmetric_output(m_P);
base::unsymmetric_output(m_A);
```

- `.partials(output, reads...)` declares d output / d read for each read (`core/material_base.h`). The read
  must be an input or an own output the callback declared in `reads()`, and the output must be an output of that
  callback (`core/material_interface.h`).
- A partial declared twice, or declared both in `partials()` and `independent_of()`, throws
  (`core/material_interface.h`).
- Each declaration allocates one block that holds the partial as its tmech value,
  `partial_t<Out, In>` of rank rank(out) + rank(in) (`core/material_interface.h`,
  `core/derivatives.h`). The block exists whether or not a derivative is requested.
- `.independent_of(reads...)` declares the partials of every output of the callback by those reads zero
  (`core/material_base.h`, `core/material_interface.h`).

The callback fills the partials while `want_partials()` is true:

```cpp
// materials/neo_hooke.h
if (base::want_partials()) {
  base::partial(m_P, m_F) = m_G * tmech::otimesu(I, I);
  base::partial(m_P, m_F_inv) = (lambda * lnJ - m_G) * tmech::otimesl(I, I); // P reads F^-T
  base::partial(m_P, m_J) = lambda / J * FinvT;
}
```

- `want_partials()` is true while the running callback is on a requested derivative
  (`core/material_interface.h`). The engine marks such callbacks with `request_partials()`
  (`core/property_engine.h`, `core/material_interface.h`) and wraps their update so that
  `run_callback()` sets the flag (`core/property_engine.h`, `core/material_interface.h`).
- Without any request no partial is computed (`tests/test_partial_derivatives.cpp`).
- `want_partial(output, read)` is true only for a block some plan reads (`core/material_interface.h`).
  A callback can skip the others:

```cpp
// materials/elastic_strain.h
if (!base::want_partials())
  return;
if (base::want_partial(m_strain, m_eps))
  base::partial(m_strain, m_eps) = sym_identity<value_type, Dim>();
for (auto const *eigenstrain : m_eigenstrains)
  if (base::want_partial(m_strain, *eigenstrain))
    base::partial(m_strain, *eigenstrain) = value_type{-1} * sym_identity<value_type, Dim>();
```

- `partial(output, read)` returns the block's value. It throws if the pair was not declared or was declared with
  other types (`core/material_interface.h`).
- `partial_of(output, read)` returns a handle found once, for use in the constructor after `partials()`. Its
  `wanted()` is `want_partial()` without a search, and `value()` is the block (`core/material_interface.h`):

```cpp
// materials/linear_elasticity.h
base::add_callback(&linear_elasticity::update_stress, m_sig)
    .reads(m_C, m_eps)
    .partials(m_sig, m_C, m_eps);
m_dsig_deps = base::partial_of(m_sig, m_eps);
m_dsig_dC = base::partial_of(m_sig, m_C);
...
void update_partials() {
  if (m_dsig_deps.wanted())
    m_dsig_deps.value() = m_C;
  if (m_dsig_dC.wanted())
    m_dsig_dC.value() = tmech::otimes(sym_identity<value_type, Dim>(), m_eps.get());
}
```

### Partials filled on request

`.fills_partials(&Derived::fill)` names a member function that fills the declared partials instead of the callback
(`core/material_base.h`). It must follow `partials()` (`core/material_interface.h`).

- The callback then always runs with `want_partials()` false (`core/material_interface.h`).
- `differentiate()` calls the fill once per update, at the values the callback left
  (`core/property_engine.h`). A flag per reader skips a second fill until the callback runs again
  (`core/material_interface.h`).
- A residual system's Newton step calls the same fill for the Jacobian's blocks only (`jacobian_reader`,
  `core/property_engine.h`).
- A callback that throws clears the flag, so the partials are filled again
  (`core/material_interface.h`; `tests/test_partial_derivatives.cpp`).
- `tests/test_partial_derivatives.cpp` checks that the values are not recomputed for the partials.

The J2 return of the benchmark uses it, so that a Newton iteration fills only dr/dΔλ:

```cpp
// benchmark/j2_residual_system.h
base::add_callback(&j2_return::compute, m_stress, m_r, m_eps_p, m_kappa)
    .reads(m_strain, m_dl, m_eig)
    .partials(m_stress, m_strain, m_dl, m_eig)
    .partials(m_r, m_strain, m_dl, m_eig)
    .fills_partials(&j2_return::fill_partials);
...
void fill_partials() {
  if (m_dr_dl.wanted())
    m_dr_dl.value() = m_plastic ? -T(3) * m_G - m_H : T(1);
  if (m_ds_dl.wanted())
    m_ds_dl.value() = m_plastic ? t2{(-T(2) * m_G) * m_N} : t2{};
  ...
```

### Tensor symmetry

A producer calls `base::output_symmetry(output, symmetry)` to specify the admissible perturbations
of a tensor. Readers inherit that space. Rank two and four default to `tensor_symmetry::minor`.
Use `base::unsymmetric_output(output)` for the full space (`none`), as for F, F⁻¹, P and dP/dF.
Rank four also permits `major` (exchange of pairs) and `minor_major` (both symmetries).

The partial must respect each side's declared symmetry. For example, `kirchhoff_to_first_piola` symmetrises dP/dτ for that reason:

```cpp
// materials/kirchhoff_to_first_piola.h
// P_ij = tau_ik F^-1_jk; tau is symmetric, so is its partial
base::partial(m_P, m_tau) = value_type{0.5} * (tmech::otimesu(I, Finv) + tmech::otimesl(I, Finv));
base::partial(m_P, m_F_inv) = tmech::otimesl(m_tau.get(), I);
```

### Constant outputs

A callback whose reads are all constant runs once and is then retired from the update loop
(`core/property_engine.h`). Its partial blocks keep the values of that run:

- `derivative()` calls `reactivate()` (`core/property_engine.h`), so a constant callback on the new
  plan runs again. Inline fills see `want_partials()` true. Separate fills run on request.
- After that it is retired again and is not rerun. The plans read its blocks on every update
  (`tests/test_partial_derivatives.cpp`: one fill over three updates).
- A `set_parameter()` bumps the revision, and the next update reruns all constants (`core/property_engine.h`).
- With the debug checks on, `verify()` reruns a constant callback and restores its fill flag, so its partials count
  as unchanged (`core/property_engine.h`).

## 3. How the engine builds and runs a plan

### Plan time: `derivative()`

`property_engine::derivative()` (`core/property_engine.h`) does the following once per (target, seed) pair:

1. **Ranks.** It reads the ranks of target and seed from the property types (`core/derivatives.h`) and checks
   them against `R` (`core/property_engine.h`).
2. **Systems passed.** `plan_derivative()` (`core/property_engine.h`) takes the upstream set of the target.
   It adds every residual system one of whose unknowns is in that set, and the upstream sets of that system's
   residuals, until nothing changes. Section 5 describes how these systems are folded.
3. **Nodes.** `plan_columns()` (`core/property_engine.h`) walks the properties in topological order,
   restricted to that upstream set. A property with an edge from a node already in the plan is examined. It becomes a node if at least one read of its callback from a node has a declared partial. Reads declared `independent_of()` add no step. The seeds are nodes 0, 1, ... and keep their own D.
4. **Steps.** For every read of such a callback that comes from a node, the material must declare the partial or
   `independent_of()`. Otherwise `derivative()` throws and names the path seed → ... → target
   (`core/property_engine.h`; `tests/test_partial_derivatives.cpp`). A read over an edge
   that is not a declared global read also throws. A missing partial off the requested paths does not
   matter (`tests/test_partial_derivatives.cpp`).
5. **Pruning.** Steps whose output does not lead to a target are removed, for example the stress beside a residual
   (`core/property_engine.h`).
6. **Compile.** `compile()` (`core/property_engine.h`) checks the ranks of every partial against its nodes. It allocates one value per D[k][j] that some step writes, with the target's D placed
   in the result slot. It lists one op per (step, seed) whose read the seed reaches:
   - read = the seed: a *seed kernel*, D[out][j] = P or += P (`core/derivative_kernels.h`);
   - otherwise a *step kernel*, D[out][j] = P · D[in][j] or += P · D[in][j] (`core/derivative_kernels.h`).
   The first op into a D assigns, later ones add (`core/property_engine.h`). So no D needs zeroing, except the
   ones only a fold writes.
7. **Requests.** Every step's callback is marked to fill its partials. Every step's block is marked as read by a
   derivative. Fills on request are listed with the plan (`core/property_engine.h`).
8. **First fill.** On an evaluated context the plan is filled at once (section 1).

Parallel paths are summed, because two ops write the same D (`tests/test_partial_derivatives.cpp`).

The kernels are chosen at compile time of the plan from tables of function pointers: 54 step kernels for
rank(out), rank(in), rank(seed) ∈ {0, 2, 4} with assign or add, and 18 seed kernels
(`core/derivative_kernels.h`). The product is
`otimes` for a scalar middle value, `dcontract` for a rank-2 one and `ddcontract` for a rank-4 one
(`core/derivative_kernels.h`). In full notation this is the row-major matrix product
out (Dim^a × Dim^s) = P (Dim^a × Dim^b) · in (Dim^b × Dim^s), checked for Dim 2 and 3 in
`tests/test_partial_derivatives.cpp`. An accumulating product with a contraction uses a scratch value
per result rank, shared by the plan's ops (`core/derivative_kernels.h`,
`core/property_engine.h`).

### The Hencky chain as an example

The deck of `tests/test_hencky_chain.cpp` has F → `log_strain` → `elastic_strain` → `linear_stress` (or
`linear_elasticity`) "tau" → `kirchhoff_to_first_piola` "hencky", with `deformation_gradient_kinematics` giving F⁻¹
and det F. For dP/dF the nodes and partials are:

| node | partial used | declared at |
|---|---|---|
| F (seed, unsymmetric) | identity δik δjl | `core/tensor_space.h` |
| log_strain::strain | d ln V / dF | `materials/log_strain.h` |
| kinematics::inverse | dF⁻¹/dF = −F⁻¹ ⊠ F⁻ᵀ | `materials/deformation_gradient_kinematics.h` |
| elastic_strain::strain | dε_e/dε = I_sym | `materials/elastic_strain.h` |
| tau::stress | dσ/dε = C | `materials/linear_stress.h` or `materials/linear_elasticity.h` |
| hencky::stress | dP/dτ and dP/dF⁻¹ | `materials/kirchhoff_to_first_piola.h` |

The two paths into `hencky::stress`, over τ and over F⁻¹, are summed. The stiffness node reads only constants and
is not on the path. `tests/test_hencky_chain.cpp` checks that the result equals the closed-form
`hencky::tangent` to 1e-12. With a thermal eigenstrain, the seed `temperature::state` reaches τ through
`thermal_eigenstrain` and the −I_sym partial of `elastic_strain`. `tests/test_hencky_chain.cpp` checks that
dP/dT matches central differences to 1e-8.

### Update time: `differentiate()`

Per update and per plan (`core/property_engine.h`):

1. Callbacks that fill partials inline have already done so during `update()`.
2. The engine requests any deferred fills (`fill_partials`, derivative reader).
3. `accumulate()` zeroes the D that only folds write, then calls every op: one indirect call of a kernel on fixed
   addresses.
4. `fold()` applies each system passed (section 5).
5. `finish()` projects the result onto the seed space if needed.

The engine resolves paths and selects contraction kernels when building the plan.
`tests/test_system_allocations.cpp` checks that an update with a requested derivative through a residual
system allocates nothing.

## 4. Packing

### Coordinates and packing

Let E have one orthonormal column per independent tensor component. Each column has
weight 1/√n on the n entries related by symmetry and zero elsewhere. Packing computes Eᵀx,
unpacking computes E times the packed vector, and a round trip projects onto the declared space.
For a symmetric matrix this gives Mandel scaling, with (Aᵢⱼ + Aⱼᵢ)/√2 for an off-diagonal pair.
The inner product of two admissible tensors equals the dot product of their coordinates.

| Rank | Symmetry | Independent components in 3D |
|---|---|---:|
| 0 | none | 1 |
| 2 | minor / none | 6 / 9 |
| 4 | minor_major / minor / major / none | 21 / 36 / 45 / 81 |

`core/tensor_space.h` defines the basis. Its ordering is internal. Use the same space to
pack and unpack each side. In particular, avoid assuming the order used by a host interface.
For a full partial P, `pack_derivative` produces the column-major block E_outᵀ P E_in.
A rank-four residual differentiated by a rank-four unknown with minor symmetry on both sides
therefore gives a 36 × 36 matrix in 3D. The partial itself remains a rank-eight tmech tensor.

Systems use these coordinates for unknowns, residuals, Jacobians and implicit solves.
`check_partials()` uses them to choose perturbations and compare columns.
The plan kernels contract full tmech values.

### The seed

For a derivative of a property by itself, `compile()` writes the projector E Eᵀ directly.
For a chain, the first kernel copies or adds the partial. After accumulation and implicit
solves, `finish()` projects each row onto the seed space. This preserves skew perturbations
of F and restricts a symmetric matrix seed to ½(δik δjl + δil δjk). For rank four the
projector also accounts for exchange of pairs when major symmetry is declared.

## 5. Residual systems

### Solving

A `residual_system` (`solvers/system.h`) owns the unknowns. The residuals are outputs of other nodes that read
the unknowns. `update()` solves the system between its inputs and the rest of the graph
(`core/property_engine.h`). The methods:

- `newton`: J = dR/dx from a derivative plan whose seeds are the unknowns and whose targets are the residuals.
  It is built in `plan_systems()` (`core/property_engine.h`), accumulated and packed into tensor-space blocks
  in `jacobian()`, and solved with `Eigen::PartialPivLU`.
- A system of one scalar unknown and one scalar residual divides instead (`solve_scalar`,
  `core/property_engine.h`). It reads the residual's own partial directly when the residual reads the
  unknown with a single step.
- `newton_fd`: forward differences per independent coordinate (`core/property_engine.h`).
- `picard`: x −= relaxation · R (`core/property_engine.h`).

The J2 radial return as a system, from the benchmark:

```cpp
// benchmark/j2_residual_system.h
p.insert<std::string>("name", "plastic");
p.insert<double>("tolerance", 1e-8);
p.insert<std::vector<nm::system_unknown>>("unknowns", {{"dlambda", nm::unknown_kind::scalar}});
p.insert<std::vector<nm::system_equation>>("equations", {{"j2::residual", "dlambda"}});
```

### Differentiating through a solved system

At the converged point R(x(p), p) = 0. The implicit function theorem gives dx/dp = −J⁻¹ B, with J = ∂R/∂x and
B = ∂R/∂p at fixed x. The engine computes it this way (`core/property_engine.h`):

1. `plan_derivative()` appends the unknowns of every system passed to the seeds and their residuals to the targets
   (`core/property_engine.h`). The unknowns are seeds, so the plan never differentiates through them.
   D[residual][p] is then ∂R/∂p at fixed x, and D[residual][x] is J.
2. Systems are folded in stage order (`core/property_engine.h`). For each system, `f.nodes` lists the nodes
   read after it: the target and the residuals of later systems.
3. **Scalar system** (one scalar unknown, one scalar residual): dx/dp = −(1/J) B, by a scale kernel of rank(p)
   (`core/property_engine.h`; `core/derivative_kernels.h`).
4. **Other systems:**
   - J (height × width) and B (height × columns of p) are packed with `tensor_space::pack_derivative`.
   - The engine factors J with `Eigen::PartialPivLU`, solves for all columns of −B and unpacks each
     unknown's rows with `unpack_derivative`. The plan allocates the matrices once.
5. The seed space determines the number of columns. For example, F has nine columns in 3D.
   `tests/test_residual_system.cpp` checks dg/dF and dB/dF against central differences.
6. For each node read later, D[node][p] += D[node][x] · dx/dp, by step kernels of (rank(node), rank(x), rank(p))
   that add (`core/property_engine.h`).
7. A zero scalar Jacobian, a non-finite Jacobian or a non-finite sensitivity triggers
   `cutback_error`. These checks do not estimate the condition number
   (`core/property_engine.h`; `tests/test_residual_system.cpp`).

A seed that a passed system reruns (a member output, or an output written by a member) is refused: the system would
solve it again. Seed an input of the system or its unknown instead (`core/property_engine.h`;
`tests/test_residual_system.cpp`).

The results are checked against closed forms (`tests/test_residual_system.cpp`) and against the shipped
`j2_kinematic_plasticity` tangent to 1e-12 (`tests/test_system_plasticity.cpp`).

### Compatible system spaces

Unknowns and residuals may be scalars or rank-two or rank-four tensors. At finalization,
`make_system()` checks that the total numbers of independent unknown and residual components
agree. Picard subtracts each residual directly from its unknown, so their descriptors must
match pairwise. Newton can use different spaces with the same total dimension. Major symmetry
of a stiffness unknown does not imply a symmetric Jacobian. See `tests/test_system_tensor4.cpp`.

## 6. Verification

### `check_partials(ctx, material, tolerance = 1e-6)`

`core/partial_check.h` compares every partial a material declares with central differences of its own
callback, at the state the context holds.

1. **Symmetry of values.** The checker reports tensor outputs and reads whose relative distance
   to their projection onto the declared space exceeds the tolerance.
2. **Fill.** Per callback, it marks all partials as wanted (`request_all_partials`), runs the callback, runs its
   fill for every reader, and packs every block before any perturbed run overwrites them.
3. **Symmetry of partials.** The checker reports non-finite packed entries and partials that violate
   the declared symmetry on either side.
4. **Step.** h = √ε · max(10⁻³, largest |component| of the read). One step for all
   components of that read.
5. **Columns.** One basis direction of the read at a time. The read is set to
   x ± h·e_k and the callback reruns. A Mandel step of h moves each off-diagonal entry by h/√2
   (`core/derivatives.h`), so the difference quotient is the packed column.
6. **Criterion per column.** error = max |fd − analytic|, size = max(largest analytic entry, largest |fd|). The column
   fails for a non-finite difference or if error > tolerance · size + 10 ε · min(largest output, size of the analytic block · (read size + h)) / h
   (`core/partial_check.h`). The second term is the rounding of the difference.
7. **Report.** The first failing column per partial is reported, with column index, error and largest entry.
8. **independent_of.** Each such read is perturbed by ±10⁻³ · read scale per component. A relative change of any
   watched output of the callback above the tolerance is reported (`core/material_interface.h`).
9. **Restore.** Reads, outputs and requests are restored on every exit, also when a perturbed run throws (`tests/test_partial_derivatives.cpp`).

It returns one line per wrong declaration. An empty vector means all partials passed:

```cpp
// tests/test_hencky_chain.cpp
for (auto const *material : ctx->materials())
  for (auto const &mismatch : nm::check_partials(*ctx, material->name()))
    ADD_FAILURE() << material->name() << ": " << mismatch;
```

`check_partials()` checks each partial alone. It does not check a plan, the seed identity or a fold. Those are
covered by the tests that compare `derivative()` with closed forms or with central differences of the whole
context (`tests/test_hencky_chain.cpp`, `tests/test_partial_derivatives.cpp`,
`tests/test_residual_system.cpp`).

### `ctx.check_derivative(parameters)`

`core/derivative_check.h` checks an analytical derivative that is a *property* (for example `j2::tangent`) against
finite differences along the host path. Each evaluation reverts the produced histories, writes the input and runs
`update()` (`core/material_context.h`, `core/derivative_check.h`).

- **Parameters** (`core/derivative_check.h`):
  - `output`, `input`, `analytical`;
  - `step` (1e-7);
  - `step_kind`: `absolute`, or `relative` = step · max(|x_k|, 1);
  - `scheme`: `central` or `forward`;
  - `components`;
  - `report_threshold` (1e-2).
- **Input.** It must be host-bound, and the output must depend on it.
- **Directions** come from the input's history codec: 1, 3, 6 (symmetric pair, both entries moved) or 9.
- **Result.** It returns the per-direction numerical and analytical columns, the norm of the difference, the
  relative error and, for a symmetric input, the norm of A_ij − A_ji of the analytical. That skew norm counts as
  error.
- **Report.** If the relative error exceeds the threshold, the mismatching components are printed.

It reads only scalars and 3D tensors (`core/derivative_check.h`). It cannot take the result of
`derivative()` as `analytical`, because that result is not a property. Usage is shown in
`docs/writing_a_material.md`, section 5.

## 7. Performance

### Cost model

The table lists what each piece of work costs and when it runs.

| when | work | where |
|---|---|---|
| `derivative()`, once per pair | graph walk over the target's upstream set, rank checks, allocation of every D, kernel selection; for systems passed: J, B, dx/dp matrices | `core/property_engine.h` |
| every `update()` | the callbacks on a plan fill their partials inside their run | `core/material_interface.h` |
| every `update()` | each fill on request, once | `core/property_engine.h` |
| every `update()` | one indirect kernel call per op | `core/property_engine.h` |
| every `update()` per system passed | scalar: one scale kernel; else pack J and B, LU of a height × width matrix, solve for width(p) columns (Dim^rank(p) for an unsymmetric p), unpack, fold ops | `core/property_engine.h` |
| every Newton iteration | J from the Jacobian plan, pack, LU | `core/property_engine.h` |

Number of ops: one per (step, seed reaching its read) (`core/property_engine.h`). Each requested
(target, seed) pair has its own plan, with its own D and ops (`core/property_engine.h`). Two targets
with the same seed do not share the products of their common part. Fills on request are shared, because of the
flag per reader.

Arithmetic per kernel in full notation, from the row-major product above: Dim^(a+b+s) multiply-adds for b > 0 and
Dim^(a+s) multiplications for b = 0. A seed kernel copies or adds Dim^(a+s) entries.

Memory per D: Dim^(rank(node)+rank(seed)) values. In 3D with doubles this is 648 B for rank 4, 5.8 KB for rank 6
and 52 KB for rank 8. Every declared partial holds one block of its rank, requested or not
(`core/material_interface.h`). The scratch values hold at most one value per result rank and plan
(`core/property_engine.h`).

### Measured

These historical measurements from the original guide predate the tensor-space changes.
See “Run benchmarks” in `README.md` for reproduction instructions.
- built with g++-14 14.2.0, `CMAKE_BUILD_TYPE=Release`, `-O3 -march=native` (`benchmark/CMakeLists.txt`);
- debug checks off;
- 5 repetitions, means shown.

The machine was an AMD Ryzen 7 PRO 6850U (8 cores, 16 threads) shared with other jobs (load average 9.5–10.6) and
with CPU frequency scaling on. The coefficient of variation was below 10 % except where noted.

Kernels (`benchmark/kernel_benchmark.cpp`, 3D, double). a.b.s are the ranks of out, of the middle value and of the
seed:

| kernel | multiply-adds | time |
|---|---:|---:|
| step 2.0.2 = | 81 | 36 ns |
| step 2.0.2 += | 81 | 54 ns |
| step 2.2.0 = | 81 | 36 ns |
| step 0.2.2 = | 81 | 41 ns |
| step 2.2.2 = | 729 | 73 ns |
| step 2.2.2 += | 729 | 85 ns |
| step 4.2.2 += | 6 561 | 0.68 µs |
| step 2.4.2 += | 6 561 | 4.9 µs |
| step 4.2.4 += | 59 049 | 7.7 µs (CV 22 %) |
| step 4.4.4 += | 531 441 | 78 µs |
| seed 2.2 (copy) | 81 | 17 ns (CV 18 %) |
| seed 4.2 (copy) | 729 | 101 ns (CV 11 %) |
| scalar fold, rank 0 / 2 / 4 | 1 / 9 / 81 | 6.8 / 7.1 / 15.5 ns |

One material point update (`benchmark/material_point_benchmark.cpp`, one `update()` per iteration, no commit):

| model | derivatives requested | elastic | plastic |
|---|---|---:|---:|
| shipped `j2_plasticity` (closed-form tangent, no plan) | none | 88 ns | 221 ns (CV 14 %) |
| J2 return node in a scalar system | dσ/dε | 210 ns | 330 ns |
| same, with thermal eigenstrain | dσ/dε | 215 ns | 355 ns |
| same | dσ/dε and dσ/dT | 332 ns | 462 ns |
| flow node and separate stress node in a scalar system | dσ/dε | 425 ns | 547 ns |

### What dominates

- **Rank.** Each rank-4 value in place of a rank-2 one, as output, middle value or seed, multiplies the
  multiply-adds by Dim² = 9. A plan of rank-2 nodes and seeds costs tens of nanoseconds per op. A rank-4 middle
  value costs microseconds (2.4.2: 4.9 µs). A rank-4 by rank-4 product costs 78 µs. The time is not proportional to
  the count: 2.4.2 and 4.2.2 have the same count and differ by a factor of 7. 4.4.4 has 9 times the count of 4.2.4
  and takes 10 times as long.
- **Number of plans.** The second request in the thermal case (dσ/dT, a scalar seed) adds 117 ns elastic and 107 ns
  plastic: 54 % of the elastic update without it (215 ns) and 30 % of the plastic one (355 ns). These numbers measure the plan's ops together with the extra partial fills of
  `j2_return`; the benchmark does not separate the two.
- **Number of nodes.** Splitting the return into a flow node and a stress node doubles the elastic update
  (210 → 425 ns). The split adds a node, partials and ops.
- **Not measured.** The plan build in `derivative()`, a non-scalar fold with its LU, and `check_partials()` have no
  benchmark.

### When partials are worth declaring

- A derivative by finite differences of the whole context costs one update per seed component: 6 for a symmetric
  rank-2 seed, 9 for F. Central differences need twice that. In the thermal J2 case above, the dσ/dT plan adds
  107-117 ns, less than one extra update (215-355 ns).
- A derivative that a material already publishes in closed form, such as `hencky::tangent` or
  `j2_plasticity`'s tangent, costs nothing extra to read. A plan for the same quantity adds its ops on every update.
  Declare partials where a derivative is not available otherwise: by another seed (temperature, a parameter
  source), through a chain of nodes, or through a residual system.
- A Newton residual system needs the partials of its members by its unknowns anyway, for J
  (`core/property_engine.h`). Declaring the partials by the system's inputs as well gives the tangent by
  the implicit function theorem at the cost of the fold.
- `fills_partials()` keeps Newton iterations from computing partials the Jacobian does not read
  (`tests/test_residual_system.cpp`).

## 8. Limits and common mistakes

### Limits

- **Node values.** Only scalars and tensors of rank 2 or 4 have derivatives. No vectors (`core/derivatives.h`,
  `core/derivative_kernels.h`). Results go up to rank 8 (`core/derivatives.h`).
- **First order only.** A partial block holds d output / d read (`core/derivatives.h`); no plan forms a
  second derivative.
- **System rows.** Residual systems require equal total widths (section 5)
  (`core/property_engine.h`, `core/derivatives.h`).
- **Refresh.** Derivatives are refreshed by `update()` only, not by `update_property()` (section 1).
- **Stateful callbacks.** A request that would rerun a `stateful()` callback must wait for
  the next `update()` (`core/property_engine.h`).
- **No sharing.** Plans are not shared between requests (section 7).
- **`check_derivative`** works in 3D only (`core/derivative_check.h`).
- **Materials without partials.**
  - `lagrangian_stress_to_first_piola` and `saint_venant_kirchhoff` declare no partials. A derivative through them
    throws at `derivative()` (`core/property_engine.h`); their dP/dF is the `tangent`
    output.
  - `seth_hill_strain` declares dE/dF (`materials/seth_hill_strain.h`).
  - The other materials with partials are those that call `.partials(`, for example `neo_hooke`,
    `linear_elasticity`, `linear_stress`, `isotropic_tangent`, `elastic_strain`, `thermal_eigenstrain`, `log_strain`,
    `deformation_gradient_kinematics` and `kirchhoff_to_first_piola`.

### Common mistakes

| mistake | what happens | where |
|---|---|---|
| a read on the path has no `partials()` and no `independent_of()` | `derivative()` throws and names the path | `core/property_engine.h` |
| the path goes over a local edge or an undeclared read | `derivative()` throws: such an edge carries no partials | `core/property_engine.h` |
| `partial()` for a pair not declared, or with other types | throws | `core/material_interface.h` |
| an F-like output not declared `unsymmetric_output()` | its seed takes the symmetric identity and drops the skew part; `check_partials()` reports the value | `core/partial_check.h`; `tests/test_partial_derivatives.cpp` |
| a partial of a symmetric value that is not minor-symmetric | the plan uses it as written; `check_partials()` reports it | `core/partial_check.h`; `tests/test_partial_derivatives.cpp` |
| a partial by F symmetrised | wrong in the skew directions; `check_partials()` reports it | `tests/test_partial_derivatives.cpp` |
| a wrong `independent_of()` | zero where it is not; `check_partials()` reports it | `tests/test_partial_derivatives.cpp` |
| `R` of the wrong rank, or another `R` for the same pair | throws | `core/property_engine.h` |
| `derivative()` from inside a callback | throws | `core/property_engine.h` |
| a seed that a passed system reruns | throws | `core/property_engine.h` |
| reading the derivative after `update_property()` | values of the last `update()` | `core/material_context.h` |

## Open points

1. **No sharing between plans.** Plans with the same seed duplicate the ops of their common part
   (`core/property_engine.h`). The code does not say whether this is a deliberate simplification.
2. **`update_property()` leaves derivatives stale.** `update_property()` reruns callbacks with `want_partials()` set
   but does not accumulate (`core/material_context.h`). No comment says whether derivatives should follow it.
3. **Kernel time above rank 2.** 2.4.2 (rank-6 partial times rank-6 D) is 7 times slower than 4.2.2 at the same
   multiply-add count. The benchmark does not show whether this comes from tmech's `ddcontract` or from memory
   traffic.
4. **Setup cost.** The measurements above exclude the cost of building the derivative plan.
