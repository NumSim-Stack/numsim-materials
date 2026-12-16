# Derivatives through the graph

This page describes how the graph computes derivatives such as dσ/dε, dP/dF or dσ/dT from partials the
materials declare. It describes the code as it is; every statement names the place that implements it.

Paths are under `include/numsim-materials/` unless they start with `tests/`, `benchmark/` or `docs/`. Line numbers
refer to the state this page was written against.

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
d property / d seed (`core/material_context.h:94-108`). `R` is the value type or a `tmech::tensor<T, Dim, r>` with
r = 2, 4, 6 or 8 (`core/derivatives.h:66-69`). Its rank must be rank(target) + rank(seed), else the call throws
(`core/property_engine.h:341-343`). Target and seed must each hold a scalar, a rank-2 or a rank-4 tensor
(`core/derivatives.h:60-64`, `core/property_engine.h:337-340`).

```cpp
// tests/test_hencky_chain.cpp:190, in TheDerivativeOfPByFIsThePublishedTangent
auto const &dP{ctx->derivative<tensor4>("hencky", "stress", "F", "deformation_gradient")};
// tests/test_hencky_chain.cpp:199, in TheDerivativeOfPByTheTemperatureMatchesCentralDifferences
auto const &dP{ctx->derivative<tensor2>("hencky", "stress", "temperature", "state")};
```

`material_point` forwards the same request with "material::property" strings
(`driver/material_point.h:135-146`).

Rules of the call:

- Only after `finalize()` (`core/material_context.h:101`).
- Not from inside a callback: it throws (`core/property_engine.h:329-330`; `tests/test_partial_derivatives.cpp:679`).
- The same (target, seed) pair asked again returns the same reference. Asked as another `R`, it throws
  (`core/property_engine.h:331-336`).
- The reference points into a heap-allocated slot the plan owns (`core/property_engine.h:347-350`), so it stays
  valid for the life of the context.
- `has_path(...)` tells whether the seed is upstream of the target (`core/material_context.h:110-120`,
  `core/property_engine.h:366-368`). Without a path the derivative stays zero
  (`tests/test_partial_derivatives.cpp:504`).

### When the result is filled

- Every `material_context::update()` runs the callbacks and then `differentiate()` (`core/material_context.h:88-92`).
  `differentiate()` runs the partial fills of each plan and then accumulates each plan
  (`core/property_engine.h:372-380`).
- A request on a context that has already been updated is filled at once: the callbacks on the plan rerun at the
  held values and the plan is accumulated (`core/property_engine.h:359-360`, `:1427-1443`;
  `tests/test_partial_derivatives.cpp:667`). Exception: if one of those callbacks is `stateful()`, nothing reruns and
  the result is filled by the next `update()` (`core/property_engine.h:1431-1433`).
- `update_property()` does not call `differentiate()` (`core/material_context.h:122-126`). The derivatives keep the
  values of the last `update()`.
- If accumulating or folding throws, the result is set to NaN before the exception leaves
  (`core/property_engine.h:1414-1423`).

## 2. What a material declares

### Partials

A callback declares, after its `reads(...)`, which partials it fills:

```cpp
// materials/neo_hooke.h:36-38
base::add_callback(&neo_hooke::update, m_P, m_A).reads(m_F, m_F_inv, m_J).partials(m_P, m_F, m_F_inv, m_J);
base::unsymmetric_output(m_P);
base::unsymmetric_output(m_A);
```

- `.partials(output, reads...)` declares d output / d read for each read (`core/material_base.h:201-207`). The read
  must be an input or an own output the callback declared in `reads()`, and the output must be an output of that
  callback (`core/material_interface.h:502-520`).
- A partial declared twice, or declared both in `partials()` and `independent_of()`, throws
  (`core/material_interface.h:513-516`, `:539-540`).
- Each declaration allocates one block that holds the partial as its tmech value,
  `partial_t<Out, In>` of rank rank(out) + rank(in) (`core/material_interface.h:517-519`,
  `core/derivatives.h:521-537`). The block exists whether or not a derivative is requested.
- `.independent_of(reads...)` declares the partials of every output of the callback by those reads zero
  (`core/material_base.h:217-223`, `core/material_interface.h:532-543`).

The callback fills the partials while `want_partials()` is true:

```cpp
// materials/neo_hooke.h:63-67
if (base::want_partials()) {
  base::partial(m_P, m_F) = m_G * tmech::otimesu(I, I);
  base::partial(m_P, m_F_inv) = (lambda * lnJ - m_G) * tmech::otimesl(I, I); // P reads F^-T
  base::partial(m_P, m_J) = lambda / J * FinvT;
}
```

- `want_partials()` is true while the running callback is on a requested derivative
  (`core/material_interface.h:462-463`). The engine marks such callbacks with `request_partials()`
  (`core/property_engine.h:351-353`, `core/material_interface.h:360-368`) and wraps their update so that
  `run_callback()` sets the flag (`core/property_engine.h:1446-1461`, `core/material_interface.h:391-410`).
- Without any request no partial is computed (`tests/test_partial_derivatives.cpp:709`).
- `want_partial(output, read)` is true only for a block some plan reads (`core/material_interface.h:465-476`).
  A callback can skip the others:

```cpp
// materials/elastic_strain.h:51-57
if (!base::want_partials())
  return;
if (base::want_partial(m_strain, m_eps))
  base::partial(m_strain, m_eps) = sym_identity<value_type, Dim>();
for (auto const *eigenstrain : m_eigenstrains)
  if (base::want_partial(m_strain, *eigenstrain))
    base::partial(m_strain, *eigenstrain) = value_type{-1} * sym_identity<value_type, Dim>();
```

- `partial(output, read)` returns the block's value. It throws if the pair was not declared or was declared with
  other types (`core/material_interface.h:478-500`).
- `partial_of(output, read)` returns a handle found once, for use in the constructor after `partials()`. Its
  `wanted()` is `want_partial()` without a search, and `value()` is the block (`core/material_interface.h:433-453`,
  `:484-489`):

```cpp
// materials/linear_elasticity.h:49-53 and :81-86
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
(`core/material_base.h:209-215`). It must follow `partials()` (`core/material_interface.h:522-530`).

- The callback then always runs with `want_partials()` false (`core/material_interface.h:391-405`).
- `differentiate()` calls the fill once per update, at the values the callback left
  (`core/property_engine.h:375-377`). A flag per reader skips a second fill until the callback runs again
  (`core/material_interface.h:380-384`, `:412-431`).
- A residual system's Newton step calls the same fill for the Jacobian's blocks only (`jacobian_reader`,
  `core/property_engine.h:978-982`).
- A callback that throws clears the flag, so the partials are filled again
  (`core/material_interface.h:406-409`; `tests/test_partial_derivatives.cpp:808`).
- `tests/test_partial_derivatives.cpp:732` checks that the values are not recomputed for the partials.

The J2 return of the benchmark uses it, so that a Newton iteration fills only dr/dΔλ:

```cpp
// benchmark/j2_residual_system.h:192-196 and :241-245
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

### Unsymmetric outputs

`base::unsymmetric_output(output)` declares a rank-2 or rank-4 output without minor symmetry, such as F, F⁻¹, P or
dP/dF (`core/material_base.h:128-136`, `core/material_interface.h:662-668`). A tensor type cannot tell a symmetric
value from an unsymmetric one (`core/derivatives.h:60-61`). The declaration changes three things:

- A seed declared unsymmetric gets the full identity δik δjl. A symmetric seed gets ½(I ⊠ I + I ⊠̲ I)
  (`core/derivative_kernels.h:121-135`, `core/property_engine.h:1574`, `:1684-1688`).
- `check_partials()` perturbs all Dim² entries of such a read and compares all entries of such an output
  (`core/partial_check.h:82-86`, `:144`).
- A residual system refuses it as an unknown or a residual (`core/property_engine.h:1091-1093`).

The engine collects the declarations at build (`core/property_engine.h:109`, `:1073-1080`).

A partial of a symmetric output must be minor-symmetric in the output's index pair. A partial by a symmetric read
must be minor-symmetric in the read's index pair. The plans use the partials as written
(`core/derivatives.h:508-510`), and `check_partials()` reports a partial that is not
(`core/partial_check.h:154-159`). `kirchhoff_to_first_piola` symmetrises dP/dτ for that reason:

```cpp
// materials/kirchhoff_to_first_piola.h:62-64
// P_ij = tau_ik F^-1_jk; tau is symmetric, so is its partial
base::partial(m_P, m_tau) = value_type{0.5} * (tmech::otimesu(I, Finv) + tmech::otimesl(I, Finv));
base::partial(m_P, m_F_inv) = tmech::otimesl(m_tau.get(), I);
```

### Constant outputs

A callback whose reads are all constant runs once and is then retired from the update loop
(`core/property_engine.h:671-743`, `:759-770`). Its partial blocks keep the values of that run:

- `derivative()` calls `reactivate()` (`core/property_engine.h:358`, `:745-749`), so a constant callback on the new
  plan runs once more, now with `want_partials()` true, and fills its partials.
- After that it is retired again and is not rerun. The plans read its blocks on every update
  (`tests/test_partial_derivatives.cpp:767`: one fill over three updates).
- A `set_parameter()` bumps the revision, and the next update reruns all constants (`core/property_engine.h:751-757`).
- With the debug checks on, `verify()` reruns a constant callback and restores its fill flag, so its partials count
  as unchanged (`core/property_engine.h:773-781`).

## 3. How the engine builds and runs a plan

### Plan time: `derivative()`

`property_engine::derivative()` (`core/property_engine.h:326-362`) does the following once per (target, seed) pair:

1. **Ranks.** It reads the ranks of target and seed from the property types (`core/derivatives.h:411-424`) and checks
   them against `R` (`core/property_engine.h:337-343`).
2. **Systems passed.** `plan_derivative()` (`core/property_engine.h:1500-1560`) takes the upstream set of the target.
   It adds every residual system one of whose unknowns is in that set, and the upstream sets of that system's
   residuals, until nothing changes (`:1502-1515`). Section 5 describes how these systems are folded.
3. **Nodes.** `plan_columns()` (`core/property_engine.h:1565-1638`) walks the properties in topological order,
   restricted to that upstream set (`:1577`). A property with an edge from a node already in the plan is examined
   (`:1578-1582`). It becomes a node if at least one read of its callback from a node has a declared partial
   (`:1616-1622`). Reads declared `independent_of()` add no step. The seeds are nodes 0, 1, ... and keep their own D
   (`:1571-1576`).
4. **Steps.** For every read of such a callback that comes from a node, the material must declare the partial or
   `independent_of()`. Otherwise `derivative()` throws and names the path seed → ... → target
   (`core/property_engine.h:1592-1604`, `:1813-1836`; `tests/test_partial_derivatives.cpp:526`). A read over an edge
   that is not a declared global read also throws (`:1614-1615`). A missing partial off the requested paths does not
   matter (`tests/test_partial_derivatives.cpp:542`).
5. **Pruning.** Steps whose output does not lead to a target are removed, for example the stress beside a residual
   (`core/property_engine.h:1628-1636`).
6. **Compile.** `compile()` (`core/property_engine.h:1642-1718`) checks the ranks of every partial against its nodes
   (`:1721-1740`). It allocates one value per D[k][j] that some step writes (`:1656-1666`), with the target's D placed
   in the result slot. It lists one op per (step, seed) whose read the seed reaches (`:1670-1683`):
   - read = the seed: a *seed kernel*, D[out][j] = P or += P (`core/derivative_kernels.h:56-65`);
   - otherwise a *step kernel*, D[out][j] = P · D[in][j] or += P · D[in][j] (`core/derivative_kernels.h:30-54`).
   The first op into a D assigns, later ones add (`core/property_engine.h:1674`). So no D needs zeroing, except the
   ones only a fold writes (`:1689-1695`).
7. **Requests.** Every step's callback is marked to fill its partials. Every step's block is marked as read by a
   derivative. Fills on request are listed with the plan (`core/property_engine.h:351-356`).
8. **First fill.** On an evaluated context the plan is filled at once (section 1).

Parallel paths are summed, because two ops write the same D (`tests/test_partial_derivatives.cpp:492`).

The kernels are chosen at compile time of the plan from tables of function pointers: 54 step kernels for
rank(out), rank(in), rank(seed) ∈ {0, 2, 4} with assign or add, and 18 seed kernels
(`core/derivative_kernels.h:75-91`). The product is
`otimes` for a scalar middle value, `dcontract` for a rank-2 one and `ddcontract` for a rank-4 one
(`core/derivative_kernels.h:35-44`). In full notation this is the row-major matrix product
out (Dim^a × Dim^s) = P (Dim^a × Dim^b) · in (Dim^b × Dim^s), checked for Dim 2 and 3 in
`tests/test_partial_derivatives.cpp:1104-1141`. An accumulating product with a contraction uses a scratch value
per result rank, shared by the plan's ops (`core/derivative_kernels.h:27-28`, `:47-50`,
`core/property_engine.h:1647-1654`).

### The Hencky chain as an example

The deck of `tests/test_hencky_chain.cpp:40-63` has F → `log_strain` → `elastic_strain` → `linear_stress` (or
`linear_elasticity`) "tau" → `kirchhoff_to_first_piola` "hencky", with `deformation_gradient_kinematics` giving F⁻¹
and det F. For dP/dF the nodes and partials are:

| node | partial used | declared at |
|---|---|---|
| F (seed, unsymmetric) | identity δik δjl | `core/derivative_kernels.h:126` |
| log_strain::strain | d ln V / dF | `materials/log_strain.h:31`, `:49-50` |
| kinematics::inverse | dF⁻¹/dF = −F⁻¹ ⊠ F⁻ᵀ | `materials/deformation_gradient_kinematics.h:32`, `:51` |
| elastic_strain::strain | dε_e/dε = I_sym | `materials/elastic_strain.h:35`, `:53-54` |
| tau::stress | dσ/dε = C | `materials/linear_stress.h:38`, `:52` or `materials/linear_elasticity.h:83` |
| hencky::stress | dP/dτ and dP/dF⁻¹ | `materials/kirchhoff_to_first_piola.h:40`, `:63-64` |

The two paths into `hencky::stress`, over τ and over F⁻¹, are summed. The stiffness node reads only constants and
is not on the path. `tests/test_hencky_chain.cpp:187-194` checks that the result equals the closed-form
`hencky::tangent` to 1e-12. With a thermal eigenstrain, the seed `temperature::state` reaches τ through
`thermal_eigenstrain` and the −I_sym partial of `elastic_strain`. `tests/test_hencky_chain.cpp:196-210` checks that
dP/dT matches central differences to 1e-8.

### Update time: `differentiate()`

Per update and per plan (`core/property_engine.h:372-380`, `:1414-1423`, `:1743-1748`):

1. The callbacks on a plan have already filled their partials during `update()`, because they run with
   `want_partials()` true.
2. Each fill on request of the plan runs once (`fill_partials`, derivative reader).
3. `accumulate()` zeroes the D that only folds write, then calls every op: one indirect call of a kernel on fixed
   addresses.
4. `fold()` applies each system passed (section 5).

No graph search or string lookup happens at update time; that is done in `derivative()`. The only rank dispatch at
update time is in the fold of a non-scalar system, which packs through a switch on the ranks
(`core/derivatives.h:369-398`).
`tests/test_system_allocations.cpp:155-163` checks that an update with a requested derivative through a residual
system allocates nothing.

## 4. Packing

### Mandel components

A symmetric index pair (i, j) maps to one Mandel component. The order is 11, 22, 33, 23, 13, 12 in 3D and 11, 22,
12 in 2D (`core/derivatives.h:96-115`). An off-diagonal component carries √2 times the entry. Packing a tensor whose
pairs are not symmetric takes the symmetric part of each pair: the component is √2 · (A_ij + A_ji)/2
(`core/derivatives.h:299-335`; table built in `:210-259`). Unpacking divides by the weights and gives back a
symmetric tensor (`:337-366`). With these weights A : B = mandel(A) · mandel(B), and D : X becomes the matrix-vector
product of the packed blocks for a minor-symmetric D (`solvers/unknown_layout.h:22-28`, `core/derivatives.h:23-28`).

A partial of rank a + b packs into a column-major block of width(a) × width(b), where width(r) = (Dim(Dim+1)/2)^(r/2):
6 × 6 for a rank-4 partial in 3D (`core/derivatives.h:83-94`, `:299-307`).

Where packing is used:

- At the LU boundary of a residual system: J, B and dx/dp (`core/property_engine.h:997-1004`, `:1766-1795`).
- For the unknowns and residuals of a system (`value_ref`, `core/property_engine.h:860-875`).
- By `check_partials()` for the columns it perturbs (`core/partial_check.h:145`, `core/derivatives.h:440-473`).

The plan's own products do **not** use packing. They contract the full tmech values
(`core/derivative_kernels.h:13-15`). See Open points.

### Unsymmetric values

An index pair of a value declared `unsymmetric_output()` keeps its Dim² entries, with (i, j) at i·Dim + j
(`core/derivatives.h:136-145`). `pack_layout(data, rank, out_rank, full_out, full_in, block)` packs a partial with a
full output pair, a full read pair, or both. Symmetric pairs still take √2-weighted Mandel components
(`core/derivatives.h:146-181`). `unpack_layout()` inverts it and gives a symmetric pair back as its symmetric part
(`:183-208`). `tests/test_partial_derivatives.cpp:1417` checks the round trip. `pack_layout` is not table driven.
It is used by `check_partials()` and, at update time, only for an unsymmetric seed folded through a residual system
(`core/derivatives.h:144-145`).

### The seed

D[seed][seed] is written once, in `compile()` (`core/property_engine.h:1684-1688`, `:1716-1717`), by
`identity()` (`core/derivative_kernels.h:121-135`):

| seed | D[seed][seed] |
|---|---|
| scalar | 1 |
| symmetric rank 2 | ½(I ⊠ I + I ⊠̲ I), i.e. ½(δik δjl + δil δjk) |
| unsymmetric rank 2 | I ⊠ I, i.e. δik δjl |
| rank 4 | Is ⊗ Is over pairs (1 2 5 6)(3 4 7 8), Is being one of the two above |

The symmetric identity projects onto the symmetric (minor-symmetric) part
(`tests/test_partial_derivatives.cpp:1143-1162`). So a derivative by a symmetric seed is the derivative along
symmetric perturbations. A derivative by F keeps the skew part of dF (`tests/test_partial_derivatives.cpp:1297-1343`).

## 5. Residual systems

### Solving

A `residual_system` (`solvers/system.h:17-52`) owns the unknowns. The residuals are outputs of other nodes that read
the unknowns. `update()` solves the system between its inputs and the rest of the graph
(`core/property_engine.h:120-131`, `:897-920`). The methods:

- `newton`: J = dR/dx from a derivative plan whose seeds are the unknowns and whose targets are the residuals.
  It is built in `plan_systems()` (`core/property_engine.h:1465-1496`), accumulated and packed into Mandel blocks
  in `jacobian()` (`:984-996`), and solved with `Eigen::PartialPivLU` (`:928-932`).
- A system of one scalar unknown and one scalar residual divides instead (`solve_scalar`,
  `core/property_engine.h:938-976`). It reads the residual's own partial directly when the residual reads the
  unknown with a single step (`:1493-1494`).
- `newton_fd`: forward differences per Mandel component (`core/property_engine.h:1015-1039`).
- `picard`: x −= R (`core/property_engine.h:924-927`).

The J2 radial return as a system, from the benchmark:

```cpp
// benchmark/j2_residual_system.h:346-349
p.insert<std::string>("name", "plastic");
p.insert<double>("tolerance", 1e-8);
p.insert<std::vector<nm::system_unknown>>("unknowns", {{"dlambda", nm::unknown_kind::scalar}});
p.insert<std::vector<nm::system_equation>>("equations", {{"j2::residual", "dlambda"}});
```

### Differentiating through a solved system

At the converged point R(x(p), p) = 0. The implicit function theorem gives dx/dp = −J⁻¹ B, with J = ∂R/∂x and
B = ∂R/∂p at fixed x. The engine computes it this way (`core/property_engine.h:1750-1798`):

1. `plan_derivative()` appends the unknowns of every system passed to the seeds and their residuals to the targets
   (`core/property_engine.h:1527-1549`). The unknowns are seeds, so the plan never differentiates through them.
   D[residual][p] is then ∂R/∂p at fixed x, and D[residual][x] is J.
2. Systems are folded in stage order (`core/property_engine.h:1518-1519`). For each system, `f.nodes` lists the nodes
   read after it: the target and the residuals of later systems (`:1553-1558`).
3. **Scalar system** (one scalar unknown, one scalar residual): dx/dp = −(1/J) B, by a scale kernel of rank(p)
   (`core/property_engine.h:1538-1539`, `:1758-1766`; `core/derivative_kernels.h:93-106`).
4. **Other systems:**
   - J (height × width) and B (height × columns of p) are packed in Mandel components (`pack_block`,
     `core/property_engine.h:997-1004`, `:1768-1776`).
   - `f.lu.compute(J)` is an `Eigen::PartialPivLU` (`core/property_engine.h:1369`, `:1778`).
   - `dx_dp = −lu.solve(B)` (`:1779-1782`).
   - Each unknown's rows are unpacked back to full notation (`:1783-1793`).
   - The matrices are allocated once, in `plan_derivative()` (`:1540-1546`).
5. **Unsymmetric seed:**
   - The columns of B and dx_dp are the Dim^rank(p) entries of p, not Mandel components (`f.full_seed`,
     `core/property_engine.h:1368`, `:1541-1542`).
   - `pack_seed_block()` packs ∂R/∂p with `pack_layout(..., full_in = true)` (`:1006-1013`).
   - `unpack_seed_columns()` inverts it with `unpack_layout` (`:1800-1806`).
   - `tests/test_residual_system.cpp:1443-1475` checks dg/dF and dB/dF against central differences by all nine
     entries of F, 1e-8 relative.
6. For each node read later, D[node][p] += D[node][x] · dx/dp, by step kernels of (rank(node), rank(x), rank(p))
   that add (`core/property_engine.h:1697-1715`, `:1794-1795`).
7. A J that is singular at the converged point throws a `cutback_error` that names the system
   (`core/property_engine.h:1757`, `:1760-1765`, `:1780-1781`; `tests/test_residual_system.cpp:1301`).

A seed that a passed system reruns (a member output, or an output written by a member) is refused: the system would
solve it again. Seed an input of the system or its unknown instead (`core/property_engine.h:1519-1524`;
`tests/test_residual_system.cpp:1310`).

The results are checked against closed forms (`tests/test_residual_system.cpp:849-917`) and against the shipped
`j2_kinematic_plasticity` tangent to 1e-12 (`tests/test_system_plasticity.cpp:219-236`, request at `:191`).

### Why unsymmetric unknowns and residuals are rejected

`make_system()` throws for an unknown or a residual declared `unsymmetric_output()`, with the message "a system
solves for scalars and symmetric tensors only" (`core/property_engine.h:1087-1095`;
`tests/test_residual_system.cpp:1427-1441`). The solver holds x and R as Mandel vectors (`value_ref::pack`/`unpack`,
`core/property_engine.h:860-875`, `:1041-1059`). Packing keeps only the symmetric part of each pair
(`core/derivatives.h:299-300`), and `pack_full` accepts system rows of rank 0 or 2 only
(`core/derivatives.h:369-398`). The unknown kinds of `residual_system` are `scalar` and `sym_tensor`
(`solvers/system.h:41-44`). The code states no further reason. The consequence of packing an unsymmetric value
would be that its skew part is lost.

An unsymmetric *seed* is allowed. Only the columns of B change (item 5 above).

## 6. Verification

### `check_partials(ctx, material, tolerance = 1e-6)`

`core/partial_check.h:55-226` compares every partial a material declares with central differences of its own
callback, at the state the context holds.

1. **Symmetry of values.** Every rank-2 or rank-4 output of the material and every value it reads is reported if its
   relative distance to its (minor-)symmetric part exceeds the tolerance and it is not declared
   `unsymmetric_output()` (`:96-116`).
2. **Fill.** Per callback, it marks all partials as wanted (`request_all_partials`), runs the callback, runs its
   fill for every reader, and packs every block before any perturbed run overwrites them (`:124-146`).
3. **Symmetry of partials.** A partial that is not minor-symmetric in the pairs of its symmetric values is reported
   and not compared further (`:154-159`).
4. **Step.** h = √ε · max(10⁻³, largest |component| of the read) (`:66-67`, `:88-93`, `:163-164`). One step for all
   components of that read.
5. **Columns.** One Mandel component of the read at a time, or one entry of an unsymmetric read. The read is set to
   x ± h·e_k and the callback reruns (`:165-170`). A Mandel step of h moves each off-diagonal entry by h/√2
   (`core/derivatives.h:465-469`), so the difference quotient is the packed column.
6. **Criterion per column.** error = max |fd − analytic|, size = max(largest analytic entry, largest |fd|). The column
   fails if error > tolerance · size + 10 ε · min(largest output, size of the analytic block · (read size + h)) / h
   (`core/partial_check.h:171-181`). The second term is the rounding of the difference.
7. **Report.** The first failing column per partial is reported, with column index, error and largest entry
   (`:182-186`).
8. **independent_of.** Each such read is perturbed by ±10⁻³ · read scale per component. A relative change of any
   watched output of the callback above the tolerance is reported (`:192-224`,
   `core/material_interface.h:335-354`).
9. **Restore.** Reads, outputs and requests are restored on every exit, also when a perturbed run throws (`:20-32`,
   `:126-138`, `:167`; `tests/test_partial_derivatives.cpp:625`).

It returns one line per wrong declaration. An empty vector means all partials passed:

```cpp
// tests/test_hencky_chain.cpp:212-220
for (auto const *material : ctx->materials())
  for (auto const &mismatch : nm::check_partials(*ctx, material->name()))
    ADD_FAILURE() << fixed << ": " << mismatch;
```

`check_partials()` checks each partial alone. It does not check a plan, the seed identity or a fold. Those are
covered by the tests that compare `derivative()` with closed forms or with central differences of the whole
context (`tests/test_hencky_chain.cpp:187-210`, `tests/test_partial_derivatives.cpp:1326`,
`tests/test_residual_system.cpp:1443`).

### `ctx.check_derivative(parameters)`

`core/derivative_check.h` checks an analytical derivative that is a *property* (for example `j2::tangent`) against
finite differences along the host path. Each evaluation reverts the produced histories, writes the input and runs
`update()` (`core/material_context.h:141-147`, `core/derivative_check.h:254-259`).

- **Parameters** (`core/derivative_check.h:41-56`):
  - `output`, `input`, `analytical`;
  - `step` (1e-7);
  - `step_kind`: `absolute`, or `relative` = step · max(|x_k|, 1);
  - `scheme`: `central` or `forward`;
  - `components`;
  - `report_threshold` (1e-2).
- **Input.** It must be host-bound, and the output must depend on it (`:236-240`).
- **Directions** come from the input's history codec: 1, 3, 6 (symmetric pair, both entries moved) or 9
  (`:110-159`).
- **Result.** It returns the per-direction numerical and analytical columns, the norm of the difference, the
  relative error and, for a symmetric input, the norm of A_ij − A_ji of the analytical. That skew norm counts as
  error (`:32-39`, `:284-305`).
- **Report.** If the relative error exceeds the threshold, the mismatching components are printed (`:186-197`).

It reads only scalars and 3D tensors (`core/derivative_check.h:60-61`). It cannot take the result of
`derivative()` as `analytical`, because that result is not a property. Usage is shown in
`docs/writing_a_material.md`, section 5.

## 7. Performance

### Cost model

The table lists what each piece of work costs and when it runs.

| when | work | where |
|---|---|---|
| `derivative()`, once per pair | graph walk over the target's upstream set, rank checks, allocation of every D, kernel selection; for systems passed: J, B, dx/dp matrices | `core/property_engine.h:1500-1718` |
| every `update()` | the callbacks on a plan fill their partials inside their run | `core/material_interface.h:391-410` |
| every `update()` | each fill on request, once | `core/property_engine.h:375-377` |
| every `update()` | one indirect kernel call per op | `core/property_engine.h:1743-1748` |
| every `update()` per system passed | scalar: one scale kernel; else pack J and B, LU of a height × width matrix, solve for width(p) columns (Dim^rank(p) for an unsymmetric p), unpack, fold ops | `core/property_engine.h:1753-1798` |
| every Newton iteration | J from the Jacobian plan, pack, LU | `core/property_engine.h:984-996`, `:928-932` |

Number of ops: one per (step, seed reaching its read) (`core/property_engine.h:1670-1683`). Each requested
(target, seed) pair has its own plan, with its own D and ops (`core/property_engine.h:331`, `:357`). Two targets
with the same seed do not share the products of their common part. Fills on request are shared, because of the
flag per reader.

Arithmetic per kernel in full notation, from the row-major product above: Dim^(a+b+s) multiply-adds for b > 0 and
Dim^(a+s) multiplications for b = 0. A seed kernel copies or adds Dim^(a+s) entries.

Memory per D: Dim^(rank(node)+rank(seed)) values. In 3D with doubles this is 648 B for rank 4, 5.8 KB for rank 6
and 52 KB for rank 8. Every declared partial holds one block of its rank, requested or not
(`core/material_interface.h:517-519`). The scratch values hold at most one value per result rank and plan
(`core/property_engine.h:1383`).

### Measured

The benchmark of `README.md`, "Run benchmarks":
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
  (`core/property_engine.h:1478-1491`). Declaring the partials by the system's inputs as well gives the tangent by
  the implicit function theorem at the cost of the fold.
- `fills_partials()` keeps Newton iterations from computing partials the Jacobian does not read
  (`tests/test_residual_system.cpp:1225-1300`).

## 8. Limits and common mistakes

### Limits

- **Node values.** Only scalars and tensors of rank 2 or 4 have derivatives. No vectors (`core/derivatives.h:60-64`,
  `core/derivative_kernels.h:67-73`). Results go up to rank 8 (`core/derivatives.h:66-69`).
- **First order only.** A partial block holds d output / d read (`core/derivatives.h:79-81`); no plan forms a
  second derivative.
- **System rows.** A residual system's unknowns and residuals are scalars or symmetric rank-2 tensors
  (`core/property_engine.h:1087-1095`, `core/derivatives.h:369-386`).
- **Refresh.** Derivatives are refreshed by `update()` only, not by `update_property()` (section 1).
- **Stateful callbacks.** A request on an evaluated context with a `stateful()` callback on the path stays zero until
  the next `update()` (`core/property_engine.h:1431-1433`).
- **No sharing.** Plans are not shared between requests (section 7).
- **`check_derivative`** works in 3D only (`core/derivative_check.h:60-61`).
- **Materials without partials.**
  - `lagrangian_stress_to_first_piola` and `saint_venant_kirchhoff` declare no partials. A derivative through them
    throws at `derivative()` (`core/property_engine.h:1583-1585`, `:1602-1603`); their dP/dF is the `tangent`
    output.
  - `seth_hill_strain` declares dE/dF (`materials/seth_hill_strain.h:48`, `:74-77`).
  - The other materials with partials are those that call `.partials(`, for example `neo_hooke`,
    `linear_elasticity`, `linear_stress`, `isotropic_tangent`, `elastic_strain`, `thermal_eigenstrain`, `log_strain`,
    `deformation_gradient_kinematics` and `kirchhoff_to_first_piola`.

### Common mistakes

| mistake | what happens | where |
|---|---|---|
| a read on the path has no `partials()` and no `independent_of()` | `derivative()` throws and names the path | `core/property_engine.h:1602-1603` |
| the path goes over a local edge or an undeclared read | `derivative()` throws: such an edge carries no partials | `core/property_engine.h:1614-1615` |
| `partial()` for a pair not declared, or with other types | throws | `core/material_interface.h:492-499` |
| an F-like output not declared `unsymmetric_output()` | its seed takes the symmetric identity and drops the skew part; `check_partials()` reports the value | `core/partial_check.h:96-116`; `tests/test_partial_derivatives.cpp:1384-1403` |
| a partial of a symmetric value that is not minor-symmetric | the plan uses it as written; `check_partials()` reports it | `core/partial_check.h:154-159`; `tests/test_partial_derivatives.cpp:886` |
| a partial by F symmetrised | wrong in the skew directions; `check_partials()` reports it | `tests/test_partial_derivatives.cpp:1359` |
| a wrong `independent_of()` | zero where it is not; `check_partials()` reports it | `tests/test_partial_derivatives.cpp:579`, `:1369` |
| `R` of the wrong rank, or another `R` for the same pair | throws | `core/property_engine.h:335`, `:341-343` |
| `derivative()` from inside a callback | throws | `core/property_engine.h:329-330` |
| a seed that a passed system reruns | throws | `core/property_engine.h:1519-1524` |
| reading the derivative after `update_property()` | values of the last `update()` | `core/material_context.h:122-126` |

## Open points

1. **Header comment versus kernels.** The header comment of `core/derivatives.h:23-28` says the chain rule over any
   middle quantity is "a plain matrix product of the packed blocks". The plan kernels instead contract full tmech
   values (`core/derivative_kernels.h:13-15`, `tests/test_partial_derivatives.cpp:1104-1105`). Packing is used only
   at the LU boundary, for system values and in the checks. The comment may predate the tmech kernels. The code does
   not say which is intended.
2. **No sharing between plans.** Plans with the same seed duplicate the ops of their common part
   (`core/property_engine.h:331`, `:357`). The code does not say whether this is a deliberate simplification.
3. **`update_property()` leaves derivatives stale.** `update_property()` reruns callbacks with `want_partials()` set
   but does not accumulate (`core/material_context.h:122-126`). No comment says whether derivatives should follow it.
4. **Kernel time above rank 2.** 2.4.2 (rank-6 partial times rank-6 D) is 7 times slower than 4.2.2 at the same
   multiply-add count. The benchmark does not show whether this comes from tmech's `ddcontract` or from memory
   traffic.
5. **Unmeasured costs.** The cost of `derivative()` itself and of a non-scalar fold is not measured by any
   benchmark.
