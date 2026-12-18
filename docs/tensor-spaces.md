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

## 7. Gradient-based solution of the self-consistent scheme (SCS)

**Implementation status:** the graph supports analytical and finite-difference Newton, but the SCS kernel in #263 still uses relaxed Picard iteration. The equations below specify the SCS Newton formulation and its analytical Jacobian for the pending integration. They do not describe an already connected SCS Newton solver. Here, “gradient-based” means using the residual's derivative (Jacobian) in Newton's method.

### 7.1 Residual and the current iteration

Hold the phase stiffnesses $C_r$, volume fractions $c_r$, shapes, orientations, and quadrature rules fixed during the local solve, with $\sum_r c_r=1$. Let $B(C)$ be the reference medium: $B=C$ for `anisotropic`, and $B=\operatorname{iso}(C)$ for `isotropised`. Define

$$
D_r=C_r-B,\qquad
Q_r=\mathbb I_s+P_r(B):D_r,\qquad
T_r=Q_r^{-1},
$$

$$
M=\sum_r c_rT_r,\qquad
A_r=T_r:M^{-1},\qquad
\mathcal H(C)=\sum_r c_r C_r:A_r,
$$

$$
R(C)=C-\mathcal H(C)=0.
$$

Here $\mathbb I_s$ is the fourth-order identity acting on symmetric second-order tensors. A colon between fourth-order tensors denotes composition by double contraction; inverses are taken on that second-order tensor space. In general these products do not commute. The normalization gives $\sum_r c_r A_r=\mathbb I_s$, provided $M$ is invertible. This identity follows algebraically from the definition of $M$, independently of numerical quadrature-weight normalization.

The current kernel evaluates $\mathcal H(C)$ and applies

$$
C_{k+1}=(1-\omega)C_k+\omega\mathcal H(C_k)
       =C_k-\omega R(C_k).
$$

Its stopping measure is $\|\mathcal H(C_k)-C_k\|_F/\|\mathcal H(C_k)\|_F$. The first starting medium is the Voigt average; subsequent calls can use the kernel's cached converged medium. That cache is a warm start, not committed graph history. These details belong to the existing Picard implementation and differ from the generic graph solver's absolute coordinate tolerance and zero/history seed options.

### 7.2 Newton update and tensor symmetry

For an admissible perturbation $H$ of $C$, the residual derivative is

$$
DR(C)[H]=H-D\mathcal H(C)[H].
$$

This linear map is represented by a rank-eight Jacobian. Using the unknown and residual bases from Section 3, its coordinate columns are

$$
(J_c)_{:a}=E_R^T\operatorname{vec}(DR(C)[H_a]),
\qquad \operatorname{vec}(H_a)=E_C e_a.
$$

Newton solves

$$
J_c\,\Delta c=-E_R^T\operatorname{vec}(R(C)),\qquad
\operatorname{vec}(C_{k+1})=\operatorname{vec}(C_k)+E_C\Delta c.
$$

Using directional derivatives constructs the matrix without requiring an explicit rank-eight inverse. Major symmetry may be declared only when the chosen constitutive model and residual preserve it. Otherwise the minor-symmetric space remains appropriate. A major-symmetric unknown still permits a nonsymmetric Newton Jacobian.

### 7.3 Derivative of Hill's polarization tensor

For the anisotropic reference in #263, each fixed quadrature direction $\xi_q$ defines an acoustic matrix and its inverse:

$$
K^{(q)}_{ik}(B)=B_{ijkl}\xi_{qj}\xi_{ql},\qquad
N^{(q)}=(K^{(q)})^{-1}.
$$

The implemented quadrature has the form

$$
P_r(B)_{ijkl}=\sum_q w_{rq}\,\mathcal S_{ij}\mathcal S_{kl}
\left[N^{(q)}_{ik}\xi_{qj}\xi_{ql}\right],
$$

where $\mathcal S$ symmetrizes an index pair. Directions and weights depend on the fixed shape and integration rule, so their derivatives with respect to the medium vanish. For $\delta B=DB(C)[H]$,

$$
\delta K^{(q)}_{ik}=\delta B_{ijkl}\xi_{qj}\xi_{ql},\qquad
\delta N^{(q)}=-N^{(q)}\,\delta K^{(q)}\,N^{(q)},
$$

$$
\delta P_{r,ijkl}=\sum_q w_{rq}\,\mathcal S_{ij}\mathcal S_{kl}
\left[\delta N^{(q)}_{ik}\xi_{qj}\xi_{ql}\right].
$$

For `anisotropic`, $\delta B=H$. This differentiates the actual discrete quadrature rule, so comparison with finite differences should use that same rule. Differentiating with respect to shape, orientation, or rule parameters would require additional terms.

### 7.4 Derivative of the concentration normalization

With phase properties fixed, the complete directional derivative is

$$
\delta D_r=-\delta B,
\qquad
\delta Q_r=\delta P_r:D_r-P_r:\delta B,
$$

$$
\delta T_r=-T_r:\delta Q_r:T_r,
\qquad
\delta M=\sum_r c_r\delta T_r,
$$

$$
\delta(M^{-1})=-M^{-1}:\delta M:M^{-1},
$$

$$
\delta A_r=\delta T_r:M^{-1}
           -T_r:M^{-1}:\delta M:M^{-1},
$$

$$
D\mathcal H(C)[H]=\sum_r c_r C_r:\delta A_r,
\qquad
DR(C)[H]=H-\sum_r c_r C_r:\delta A_r.
$$

Both $\delta P_r$ and the derivative of $M^{-1}$ are required for the exact Newton Jacobian. Freezing either gives an approximate Jacobian. The ordering of the tensor products must be preserved. If phase stiffnesses or fractions are themselves functions of the unknown, their derivatives must also be included; the formulas above assume they are external inputs to this solve.

### 7.5 Isotropised reference medium

In 3D the existing isotropic projection is

$$
K=\frac{\mathbb P_{\mathrm{vol}}::C}{3},\qquad
G=\frac{\mathbb P_{\mathrm{dev}}::C}{10},\qquad
B=3K\mathbb P_{\mathrm{vol}}+2G\mathbb P_{\mathrm{dev}}.
$$

Here $::$ denotes contraction over all four indices. The projection is linear, so $\delta B=\operatorname{iso}(H)$ with the same formulas for $\delta K$ and $\delta G$. The current isotropised branch uses the analytical Eshelby tensor through

$$
P_r(B)=S_r(\nu):B^{-1},\qquad
\nu=\frac{3K-2G}{2(3K+G)}.
$$

To differentiate that implementation,

$$
\delta\nu=\frac{9(G\,\delta K-K\,\delta G)}{2(3K+G)^2},
$$

$$
\delta P_r=
\frac{\partial S_r}{\partial\nu}\,\delta\nu:B^{-1}
-S_r:B^{-1}:\delta B:B^{-1}.
$$

Insert this $\delta P_r$ into Section 7.4. The leading term of $DR(C)[H]$ remains $H$, because the residual is $C-\mathcal H(C)$, even though its reference medium is isotropised. Replacing the analytical Eshelby evaluation with numerical Hill quadrature would require validating the resulting numerical approximation as well as its derivative.

### 7.6 Integration and verification still required

The pending graph integration should expose $R(C)$ and use `newton_fd` as an initial reference for the analytical Jacobian. For admissible directions $H$, verify

$$
DR(C)[H]\approx\frac{R(C+hH)-R(C-hH)}{2h}
$$

over a range of step sizes, using identical quadrature rules. Also check $\sum_r c_r A_r=\mathbb I_s$ and $\sum_r c_r\delta A_r=0$. These are proposed SCS derivative checks; the graph tests described in Section 6 do not yet test this SCS Jacobian.

The integration must choose a valid initial medium, a residual scale, and a policy for steps that leave the admissible reference-medium domain or make an acoustic/concentration inverse singular. The current graph Newton method has no line search. A future damped update could use $C_{k+1}=C_k+\alpha\Delta C$; such damping is not currently implemented for graph Newton. Likewise, the existing SCS relative stopping measure must be translated explicitly rather than assumed equivalent to the graph's absolute coordinate tolerance.
