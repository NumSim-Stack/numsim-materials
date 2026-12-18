# Tensor spaces in the property graph

The graph treats tensor rank, tensor symmetry, and numerical coordinates as separate concepts. Rank determines the number of indices; symmetry defines the admissible values and perturbations; the solver derives coordinates for that space. The same declaration is used for Newton assembly, derivative identities, implicit differentiation, and partial checking.

## 1. Supported spaces

For dimension $d$, let $m=d(d+1)/2$. For a fourth-order tensor $C$:

| Identifier | Constraints | Independent components | 2D | 3D |
|---|---|---:|---:|---:|
| `none` | None | $d^4$ | 16 | 81 |
| `minor` | $C_{ijkl}=C_{jikl}=C_{ijlk}$ | $m^2$ | 9 | 36 |
| `major` | $C_{ijkl}=C_{klij}$ | $d^2(d^2+1)/2$ | 10 | 45 |
| `minor_major` | Minor and major symmetry | $m(m+1)/2$ | 6 | 21 |

Minor symmetry applies within **both** index pairs. Major symmetry alone does not imply either minor symmetry. For rank two, `minor` means ordinary matrix symmetry and gives $m$ components; `none` gives $d^2$. Scalars use rank zero and `none`. Other ranks and major symmetry on rank-two tensors are rejected by `tensor_descriptor::validate()`.

The rank of a graph property comes from its C++ value type. The producer declares symmetry:

```cpp
using tensor4 = tmech::tensor<value_type, Dim, 4>;
auto& C = base::template add_output<tensor4>("tangent");
base::output_symmetry(C, tensor_symmetry::minor_major);
```

The declaration is stored by the material against the output property. Readers inherit it through their source connection; the graph collects these declarations during finalization. Existing tensor outputs default to `minor`. `unsymmetric_output(C)` remains shorthand for declaring `none`.

A runtime graph system can declare its unknown explicitly:

```json
{
  "type": "system",
  "method": "newton",
  "unknowns": [
    {"name": "C", "rank": 4, "symmetry": "minor_major", "seed": "history"}
  ],
  "equations": [{"residual": "rows::residual", "for": "C"}]
}
```

This is the solver configuration, not a complete material deck: the residual-producing material `rows` must also exist and declare its output space. Legacy `kind` values `scalar`, `sym_tensor`, and `sym_tensor4` remain accepted; the tensor kinds imply minor symmetry. JSON cannot combine `kind` with `rank` or `symmetry`.

## 2. Orthonormal coordinates and projectors

Flatten a rank-$r$ tensor into a vector $x\in\mathbb{R}^{d^r}$ using the existing full tensor storage order. Let the columns of $E\in\mathbb{R}^{d^r\times n}$ be an orthonormal basis for its declared space:

$$
E^T E=I_n,\qquad q=E^T x,\qquad x=E q\quad\text{for admissible }x.
$$

Here $q$ contains the independent coordinates. For an arbitrary full tensor, packing and unpacking gives its orthogonal projection:

$$
\Pi=EE^T,\qquad \operatorname{unpack}(\operatorname{pack}(x))=\Pi x.
$$

`tensor_space<T, Dim>` constructs the basis from permutation orbits of index tuples. It sorts each index pair when minor symmetry is declared and orders the two pairs when major symmetry is declared. For an orbit $\mathcal O_a$ containing $k_a$ full entries, its basis vector has value $1/\sqrt{k_a}$ on those entries and zero elsewhere. Consequently,

$$
q_a=\frac{1}{\sqrt{k_a}}\sum_{i\in\mathcal O_a}x_i,
\qquad
(\Pi x)_i=\frac{1}{k_a}\sum_{j\in\mathcal O_a}x_j
\quad(i\in\mathcal O_a).
$$

For example, a symmetric rank-two shear coordinate is $(A_{12}+A_{21})/\sqrt{2}$, or $\sqrt{2}A_{12}$ for an admissible tensor. This is the Mandel weighting. The implementation generalizes that construction to the declared symmetry; coordinate ordering is internal and need not match a conventional Mandel ordering.

For admissible tensors, orthonormal coordinates preserve the Frobenius inner product and norm:

$$
x^T y=q_x^T q_y,\qquad \|x\|_F=\|q_x\|_2.
$$

This equality concerns the Euclidean norm. The solver's infinity-norm convergence criterion is a coordinate criterion and is not generally invariant under a change of orthonormal basis.

## 3. Jacobians and Newton's method

Consider a residual $R(C,p)=0$, where $C$ is an unknown tensor and $p$ denotes external inputs. Let $E_C$ and $E_R$ describe the unknown and residual spaces. Define

$$
c=E_C^T\operatorname{vec}(C),\qquad
r=E_R^T\operatorname{vec}(R).
$$

For the full derivative $J=\partial R/\partial C$, the coordinate Jacobian is

$$
J_c=E_R^T J E_C.
$$

For a rank-four unknown and residual, $J$ is rank eight:

$$
J_{ijkl\,mnop}\,\Delta C_{mnop}=-R_{ijkl}.
$$

The implementation solves the equivalent coordinate equation with general LU:

$$
J_c\,\Delta c=-r,\qquad c_{k+1}=c_k+\Delta c.
$$

For matching fourth-order spaces in 3D, this produces an $81\times81$, $36\times36$, $45\times45$, or $21\times21$ matrix. For mixed systems, each unknown and residual contributes its own coordinate block. Finalization rejects unequal total numbers of unknown and residual components; it does not prove that the declared spaces match the physical model.

Major symmetry of $C$ restricts admissible updates. It does **not** make $J_c$ symmetric: even on a 21-dimensional space, a residual can have a nonsymmetric Jacobian. The implementation therefore makes no positive-definiteness or symmetric-factorization assumption.

`property_engine` retains its dedicated scalar solve. Tensor and mixed systems use the general coordinate assembly; there is no separate single-tensor Newton specialization. The solve factors a matrix rather than explicitly inverting a rank-eight tensor.

For `newton_fd`, the graph perturbs independent coordinates, reconstructs the full unknown, reruns the residual callbacks, and differences the packed residual. The forward-difference step is

$$
h_j=\sqrt{\epsilon}\max(|c_j|,s),\qquad
s=\begin{cases}\|c\|_\infty,&\|c\|_\infty>0,\\1,&\text{otherwise}.\end{cases}
$$

The denominator uses the actually representable increment $(c_j+h_j)-c_j$. Tensor-system convergence requires a finite packed residual with $\|r\|_\infty\leq\text{tolerance}$. Newton currently takes full steps without a line search. The separate `picard` method applies $c\leftarrow c-r$ and requires the residual to define an appropriate fixed-point update.

## 4. Graph derivatives and implicit differentiation

The identity derivative of a constrained tensor is its projector in full notation:

$$
\frac{\partial x}{\partial x}=\Pi=EE^T.
$$

For symmetric rank-two tensors this is

$$
\Pi_{ij\,kl}=\tfrac12(\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk}).
$$

For fourth-order tensors the corresponding projector is rank eight and follows the selected permutation orbits. The graph uses these identities for seed derivatives. For major and combined symmetry, the direct-seed path explicitly contracts the supplied partial with the seed projector, avoiding the former shortcut that simply copied the partial. Legacy full/minor direct paths retain their existing canonical-partial convention.

Packing a derivative uses `pack_derivative()` to compute $E_R^T J E_C$. Unpacking uses `unpack_derivative()` to compute $E_R J_c E_C^T$. Unpacking therefore returns the canonical full representation on the declared spaces, not arbitrary components outside them. Full derivative storage places output indices first; packed matrices use column-major storage.

At a converged, differentiable root with an invertible coordinate Jacobian, differentiation with respect to an external input $p$ gives

$$
J_c\frac{\partial c}{\partial p_c}+B_c=0,
\qquad
B_c=E_R^T\frac{\partial R}{\partial p}E_p.
$$

The engine solves

$$
\frac{\partial c}{\partial p_c}=-J_c^{-1}B_c
$$

using LU, then reconstructs the full derivative as $E_C(\partial c/\partial p_c)E_p^T$. Downstream derivatives include both their direct input dependence and their dependence through the solved unknown. This is implicit differentiation of the converged residual equation, not differentiation of a finite sequence of Newton or Picard iterations.

Choosing `newton_fd` supplies a numerical Jacobian for the solve; it does not supply missing analytical graph partials for a later implicit-derivative request. The current implementation rejects non-finite solve results, but does not estimate the Jacobian's condition number.

## 5. Validation and history storage

`check_partials()` checks output values against their declared spaces, compares analytical blocks with central differences along admissible input directions, and reports partial components outside the declared output/input spaces. Material authors should supply canonical partials on those spaces. Declaration validation does not establish physical properties such as positive-definiteness, isotropy, or energy consistency.

Packing projects onto the declared space. Consequently, declaring an incorrect symmetry can discard information; it is not a substitute for checking the residual producer. Symmetry checking is available through `check_partials()`, rather than being a universal runtime assertion on every value update.

Solver coordinates and host history storage serve different purposes. For 3D histories without an explicit codec, `none` and `major` select full spatial storage: 9 entries for rank two and 81 for rank four, with every tensor leg rotated. Existing minor-symmetric codecs remain in use for `minor` and `minor_major`; a rank-four history may therefore occupy 36 host slots even when the solve uses 21 coordinates. Explicit codecs remain authoritative and must represent the declared space. These automatic codec choices apply in 3D; the new tests also exercise internal history commit/update behavior in 2D.

## 6. Implementation map and coverage

| Source | Responsibility |
|---|---|
| [`tensor_space.h`](../include/numsim-materials/core/tensor_space.h) | Symmetry identifiers, descriptor validation, orbit basis, coordinate transforms, projectors |
| [`material_interface.h`](../include/numsim-materials/core/material_interface.h), [`material_base.h`](../include/numsim-materials/core/material_base.h) | Producer declarations and history-codec selection |
| [`unknown_spec.h`](../include/numsim-materials/core/unknown_spec.h), [`system.h`](../include/numsim-materials/solvers/system.h), [`json_parameter_converter.h`](../include/numsim-materials/io/json_parameter_converter.h) | Runtime unknown declarations and legacy compatibility |
| [`property_engine.h`](../include/numsim-materials/core/property_engine.h) | Coordinate layouts, Newton assembly, seed projection, implicit derivative solves |
| [`derivatives.h`](../include/numsim-materials/core/derivatives.h), [`partial_check.h`](../include/numsim-materials/core/partial_check.h) | Partial access and checking in declared spaces |
| [`history_codec.h`](../include/numsim-materials/core/history_codec.h) | Full spatial tensor storage and rotation |

[`test_system_tensor4.cpp`](../tests/test_system_tensor4.cpp) covers all four symmetry classes in 2D and 3D, analytical and finite-difference Newton, nonsymmetric Jacobians, rank-eight implicit derivatives, direct major-symmetric seed projection, JSON validation, and history round trips. Existing graph-system, derivative, vector-Newton, and history-codec suites provide regression coverage.

This implementation supplies the graph solver foundation for self-consistent homogenization. It does not itself migrate the self-consistent kernel's internal Picard iteration into graph residual nodes.
