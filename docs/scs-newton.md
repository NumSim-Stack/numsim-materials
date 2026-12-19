# Self-consistent homogenization: derivatives and Newton solution

See the [UML diagrams](scs-uml/README.md) for the classes and the shared Picard and Newton iteration.

This document derives the equations implemented by [`self_consistent_residual`](../include/numsim-materials/materials/self_consistent_residual.h) and explains how the property graph builds their derivatives. It covers the physical residual, its complete linearization, the actual scaled Newton update, and sensitivities of the converged stiffness. For the generic tensor-space implementation see [Tensor spaces in the property graph](tensor-spaces.md); for a runnable wiring pattern see [the SCS JSON configuration](tensor-spaces.md#76-graph-implementation-and-configuration).

See the [numerical validation report](scs-validation/README.md) for measured convergence, full Jacobian comparisons, implicit sensitivities and timings for both reference media.

## 1. Notation and assumptions

There are $n$ phases with stiffnesses $C_r$ and volume fractions $c_r\geq0$, $\sum_{r=1}^n c_r=1$. The effective stiffness $C$ is unknown. All stiffnesses are fourth-order tensors acting on symmetric second-order strains. Phase properties, shapes, orientations, and quadrature rules are fixed during a local SCS solve. They may change between solves.

For fourth-order tensors, composition and the Frobenius inner product mean

$$
(A:B)_{ijkl}=A_{ijmn}B_{mnkl},\qquad
A::B=A_{ijkl}B_{ijkl}.
$$

Repeated indices are summed. Tensor composition is generally noncommutative. $\mathbb I_s$ is the fourth-order identity on symmetric strains. Inverses such as $T^{-1}$ are inverses on that strain space. $\mathcal I_4$ denotes the identity **map on fourth-order perturbations**, so $\mathcal I_4[H]=H$; its full tensor representation is rank eight. These two identities must not be confused.

A directional derivative is defined by

$$
DF(C)[H]=\left.\frac{d}{d\epsilon}F(C+\epsilon H)\right|_{\epsilon=0}.
$$

For a fourth-order output and input, this is a linear map with rank-eight components:

$$
DF(C)[H]_{ijkl}=\frac{\partial F_{ijkl}}{\partial C_{mnop}}H_{mnop}.
$$

Every inverse below is assumed to exist. The formulas describe differentiable states; they do not prove existence or uniqueness of the effective medium.

## 2. SCS as a nonlinear tensor equation

The reference medium is

$$
B(C)=\begin{cases}
C,&\texttt{anisotropic},\\
\operatorname{iso}(C),&\texttt{isotropised}.
\end{cases}
$$

The polarization $P_r(B)$ depends on the reference stiffness and the fixed shape of phase $r$. Define, in this order,

$$
D_r=C_r-B,\qquad Q_r=\mathbb I_s+P_r:D_r,\qquad T_r=Q_r^{-1},
$$

$$
M=\sum_r c_rT_r,\qquad N=M^{-1},\qquad A_r=T_r:N.
$$

$T_r$ is the dilute concentration in the reference medium. $A_r$ is its normalized concentration. The normalization satisfies

$$
\sum_r c_r A_r=M:N=\mathbb I_s.
$$

The effective-stiffness map and the SCS residual are

$$
\mathcal H(C)=\sum_r c_r C_r:A_r(C),\qquad
\boxed{R(C)=C-\mathcal H(C)=0.}
$$

This is the normalized, all-phase formulation implemented here. Every phase has a shape, including a phase named `matrix`. The material name does not give that phase a special role in these equations.

## 3. Picard, a residual gradient, and Newton

The default kernel method is relaxed Picard. Its update is

$$
C_{k+1}=C_k-\omega R(C_k),\qquad 0<\omega\leq1.
$$

Its local error propagation near a root $C_*$ is governed by $\mathcal I_4-\omega DR(C_*)$. Local convergence requires suitable contraction properties; simply reducing the residual in one step does not establish convergence.

Newton instead linearizes the **same residual**:

$$
R(C_k+\Delta C)=R(C_k)+DR(C_k)[\Delta C]+O(\|\Delta C\|^2).
$$

Thus the Newton correction and update are

$$
\boxed{DR(C_k)[\Delta C]=-R(C_k),\qquad C_{k+1}=C_k+\Delta C.}
$$

Here “SCS with gradient” means using the residual Jacobian $DR$. There is no separate gradient-descent solver in this implementation. To distinguish these concepts, in independent coordinates $x$ with residual $r(x)$ one could define a least-squares objective

$$
\phi(x)=\tfrac12 r(x)^T r(x),\qquad \nabla\phi(x)=J(x)^T r(x).
$$

Gradient descent would use $\Delta x=-\alpha J^T r$, whereas Newton solves $J\Delta x=-r$. The code implements the latter using general LU, not normal equations or an explicit inverse. Local quadratic Newton convergence requires a nonsingular Jacobian, sufficient smoothness, and a sufficiently close starting point. Full steps are currently used; no line search or trust region is implemented.

## 4. Differentiating the reference medium and Hill polarization

For an effective-stiffness perturbation $H$, write $L_B[H]=DB(C)[H]$. In the anisotropic case $L_B[H]=H$. In 3D the isotropised case uses the orthogonal projection

$$
\mathbb P_v=\tfrac13 I\otimes I,\qquad \mathbb P_d=\mathbb I_s-\mathbb P_v,
$$

$$
B=(\mathbb P_v::C)\mathbb P_v+\tfrac15(\mathbb P_d::C)\mathbb P_d,
$$

$$
L_B[H]=(\mathbb P_v::H)\mathbb P_v+\tfrac15(\mathbb P_d::H)\mathbb P_d.
$$

Equivalently, $B=3K\mathbb P_v+2\mu\mathbb P_d$, where $K=(\mathbb P_v::C)/3$ and $\mu=(\mathbb P_d::C)/10$. The projection is linear, so its derivative is the same projection.

For an anisotropic reference, each phase’s fixed quadrature nodes $(\xi_{rq},w_{rq})$ define the acoustic matrix

$$
K^{rq}_{ik}=B_{ijkl}\xi_{rqj}\xi_{rql}.
$$

Here $K^{rq}$ is a matrix, distinct from the scalar bulk modulus $K$. With $\operatorname{sym}_{ij}$ denoting symmetrization of the indicated pair, define

$$
\Gamma^{rq}_{ijkl}=\operatorname{sym}_{ij}\operatorname{sym}_{kl}
\left[(K^{rq})^{-1}_{ik}\xi_{rqj}\xi_{rql}\right],\qquad
P_r(B)=\sum_q w_{rq}\Gamma^{rq}.
$$

Differentiating $K K^{-1}=I$ gives the inverse rule

$$
\delta(K^{-1})=-K^{-1}(\delta K)K^{-1},\qquad
\delta K^{rq}_{ik}=\delta B_{ijkl}\xi_{rqj}\xi_{rql}.
$$

A compact form follows by letting $V_\xi e=e\xi$ for symmetric strain $e$. Its adjoint is $V_\xi^*v=\operatorname{sym}(v\otimes\xi)$. Minor symmetry gives

$$
K=V_\xi B V_\xi^*,\qquad \Gamma=V_\xi^*K^{-1}V_\xi,
\qquad \delta\Gamma=-\Gamma:\delta B:\Gamma.
$$

Therefore the implemented polarization gradient is

$$
\boxed{L_{P_r}[H_B]=DP_r(B)[H_B]
=-\sum_q w_{rq}\Gamma^{rq}:H_B:\Gamma^{rq}.}
$$

In components, with output indices first,

$$
\frac{\partial P_{r,ijkl}}{\partial B_{mnop}}
=-\sum_q w_{rq}\Gamma^{rq}_{ijmn}\Gamma^{rq}_{opkl}.
$$

This formula does not assume major symmetry. [`hill_with_derivative`](../include/numsim-materials/core/polarisation.h) accumulates this rank-eight tensor together with $P_r$. It differentiates the actual discrete quadrature, holding its weights and directions fixed. Shape or orientation derivatives would require additional terms and are not implemented here.

### Analytical Eshelby polarisation

For an isotropised reference, both solvers use the shape's analytical Eshelby tensor. Let $G$ denote the shear modulus, $m=K+4G/3$, and $V,D$ the volumetric and deviatoric projectors. For a fixed geometry the transverse and longitudinal acoustic projectors are independent of the moduli. Their coefficients are $1/G$ and $1/m$, respectively. Consequently,

$$
P=S(\nu):\left(\frac{V}{3K}+\frac{D}{2G}\right)
=\frac{A}{G}+\frac{L}{m}.
$$

Here $A,L$ denote two geometry tensors for one phase, distinct from its concentration $A_r$. At binding, [the analytical strategy](../include/numsim-materials/mean_field/eshelby_polarisation.h) evaluates $S$ at unit shear with $\nu=0$ and $\nu=1/3$. These give $K=2/3$ and $K=8/3$, so the corresponding Hill tensors are $P_0=A+L/2$ and $P_1=A+L/4$. Solving gives $A=2P_1-P_0$ and $L=4(P_0-P_1)$. This is an exact change of basis for the fixed-shape Eshelby law. The two tensors occupy 1,296 bytes per phase in double precision.

The graph uses fourth-order partials

$$
\partial_K P=-L/m^2,\qquad
\partial_G P=-A/G^2-4L/(3m^2).
$$

These are equivalent to the [Eshelby chain rule](tensor-spaces.md#75-isotropised-reference-medium). The evaluation needs no angular quadrature or rank-eight polarisation cache. It remains defined for indefinite trial states with nonsingular acoustic modes. Singular or nonfinite acoustic modes trigger a cutback.

The outputs `reference_bulk_modulus` and `reference_shear_modulus` feed both `reference_tangent` and the phase polarisations. For an isotropised reference, seed a polarisation derivative at one of these moduli or at the trial stiffness. The reference tangent is a sibling output and no longer supplies an unrestricted medium derivative in this branch.

## 5. Complete SCS Jacobian

Keep $C_r$ and $c_r$ fixed and perturb $C$ by $H$. The full directional calculation is

$$
\delta B=L_B[H],\qquad \delta P_r=L_{P_r}[\delta B],\qquad \delta D_r=-\delta B,
$$

$$
\delta Q_r=\delta P_r:D_r-P_r:\delta B,
\qquad \delta T_r=-T_r:\delta Q_r:T_r,
$$

$$
\delta M=\sum_r c_r\delta T_r,\qquad
\delta N=-N:\delta M:N,
$$

$$
\delta A_r=\delta T_r:N+T_r:\delta N
           =\delta T_r:N-A_r:\delta M:N,
$$

$$
\boxed{\mathcal J[H]=DR(C)[H]=H-\sum_r c_r C_r:\delta A_r.}
$$

These equations specify every column of the Newton Jacobian. An equivalent operator composition makes the dependencies explicit. Define

$$
\mathcal L_r[H]
=-T_r:\left(L_{P_r}[L_B[H]]:D_r-P_r:L_B[H]\right):T_r,
\qquad
\mathcal L_M[H]=\sum_s c_s\mathcal L_s[H].
$$

Then

$$
\boxed{\mathcal J[H]=H-
\sum_r c_r C_r:\left(\mathcal L_r[H]:N-A_r:\mathcal L_M[H]:N\right).}
$$

Freezing $P_r$ omits the first term inside $\mathcal L_r$; freezing $N$ omits the second term inside the final parentheses. Either choice changes the Newton Jacobian. In particular, differentiating only the explicit contrast $C_r-B$ is insufficient.

A useful derivative identity follows from normalization:

$$
\sum_r c_r\delta A_r
=\delta M:N-M:N:\delta M:N=0.
$$

It holds for fixed fractions and provides a check on the inverse-normalization derivative and product order.

## 6. What the derivative graph actually assembles

A callback declares partial derivatives with respect to its **immediate reads**, holding its other reads independent. The graph supplies their dependence on upstream values. For example, the partial of $T_r$ with respect to $B$ holds $P_r$ fixed; the separate path through $P_r$ supplies the missing polarization term.

The local partial maps in the implementation are:

| Callback / output | Perturbed immediate read | Local partial applied to a perturbation |
|---|---|---|
| `trial()` / $C=C_V+sU$ | $U$, $C_r$, $c_r$ | $sH_U$; $c_rH_r$; $C_r\eta_r$ |
| `reference()` (anisotropic) / $B$ | $C$ | $H$ |
| `moduli()` (isotropised) / $K,G$ | $C$ | $V::H/3$, $D::H/10$ |
| `isotropic_reference()` / $B$ | $K,G$ | $3V\,\delta K+2D\,\delta G$ |
| `analytical_polarisation()` / $P_r$ | $K,G$ | $\partial_K P_r\,\delta K+\partial_G P_r\,\delta G$ |
| `polarisation()` / $P_r$ | $B$ | $L_{P_r}[H_B]$ |
| `dilute(r)` / $T_r$ | $B$ | $+T_r:P_r:H_B:T_r$ |
| `dilute(r)` / $T_r$ | $P_r$ | $-T_r:H_P:D_r:T_r$ |
| `dilute(r)` / $T_r$ | $C_r$ | $-T_r:P_r:H_r:T_r$ |
| `normalize()` / $N$ | $T_r$ | $-c_rN:H_T:N$ |
| `normalize()` / $N$ | $c_r$ | $-N:T_r:N\,\eta_r$ |
| `concentration(r)` / $A_r$ | $T_r$, $N$ | $H_T:N$; $T_r:H_N$ |
| `residual()` / $\widehat R$ | $C$ | $H/s$ |
| `residual()` / $\widehat R$ | $C_r$, $A_r$, $c_r$ | $-c_rH_r:A_r/s$; $-c_rC_r:H_A/s$; $-(C_r:A_r)\eta_r/s$ |

Here $s>0$ is fixed, $C_V=\sum_r c_rC_r$, and $\eta_r$ is a scalar fraction perturbation. Cross-phase local partials of $T_r$ and $A_r$ are zero when the other immediate reads are held fixed. Cross-phase **total** derivatives are generally nonzero because the phases share $B$ and $N$.

The implementation binds separate indexed callbacks for each $T_r$ and $A_r$. Their immediate reads
contain only that phase's inputs and the shared reference/normalization. Consequently, it allocates no
rank-eight blocks for identically zero cross-phase local partials: local partial storage grows as $O(n)$.
Global phase tangent and fraction relays declare identity partials, allowing sensitivities to propagate
through the standard `phase` material to upstream modulus and fraction producers. Local tangent relays
retain their previous-pass Picard semantics and do not provide this analytical tangent derivative.

For a node $y=f(z_1,\ldots,z_m)$ and a derivative seed $u$, the graph applies

$$
D_u y=\sum_j (\partial_{z_j}f)\circ D_u z_j.
$$

Let $E_y$ and $E_z$ be orthonormal bases for the declared output and input tensor spaces. Each local partial $L_{yz}$ is packed as

$$
\overline L_{yz}=E_y^T L_{yz}E_z.
$$

Consequently, a graph step is ordinary matrix multiplication and addition:

$$
\overline D_u y=\sum_j\overline L_{y z_j}\,\overline D_u z_j.
$$

The full identity seed is the projector $E_uE_u^T$; in independent coordinates it is $I$. Intermediate spaces may have different ranks. Derivative order is determined by the output and input ranks, so a fourth-order to fourth-order partial has eight indices.

For a local map $H \mapsto a A:H:B$, [`sandwich_derivative`](../include/numsim-materials/mean_field/self_consistent.h) writes $a A_{ijmn} B_{opkl}$ directly into the destination rank-eight tmech tensor. Identity factors use the minor-symmetric identity. The isotropic projection uses the volumetric and deviatoric projectors. The graph composes these local blocks into the residual Jacobian.

Volume fractions must sum to one on every physical update. When `check_partials()` probes an individual fraction, it temporarily evaluates the same algebra off the simplex. To check a physical sensitivity, vary complementary fractions together and solve again.

**Memory planning.** A full double-precision rank-eight tmech tensor occupies 52,488 bytes.
For 2, 20 and 100 phases the anisotropic residual declared 23, 203 and 1,003 such local blocks, respectively.
In a Linux GCC 14 release probe, peak process RSS for one context was about 7, 23 and 98 MiB,
including the executable, graph, relays, Newton solve and one implicit sensitivity. The probe used
equal fractions, alternating bulk/shear moduli (3, 1) and (30, 12), identical spherical rules and
a shared scalar load. Budget separately for each concurrently resident context. Identical quadrature
rules share an integration within each pass, while the graph keeps each phase's partials separately.

## 7. The scaled Newton update used in the code

The system unknown is a dimensionless fourth-order correction $U$, with

$$
C=C_V+sU,\qquad C_V=\sum_r c_rC_r,\qquad
\widehat R(U,p)=\frac{R(C_V(p)+sU,p)}{s}.
$$

Here $p$ collects external phase inputs. With the default zero seed $U_0=0$, the initial medium is $C_V$. This avoids starting from zero stiffness. Positive-definite phase stiffnesses with nonnegative, unit-sum fractions give a positive-definite Voigt medium; later Newton iterates are not constrained to preserve that property.

For fixed $p$ and $s$,

$$
D_U\widehat R[H_U]
=\frac1s\mathcal J[sH_U]=\mathcal J[H_U].
$$

The factors of $s$ cancel in the unknown Jacobian, but the residual and update are scaled. Let $E$ span the minor-symmetric fourth-order space, $u=E^T\operatorname{vec}(U)$, and

$$
\widehat r=\frac1s E^T\operatorname{vec}(R),\qquad J_u=E^T\mathcal J E.
$$

The implemented update is

$$
\boxed{J_u\Delta u=-\widehat r,\qquad
u_{k+1}=u_k+\Delta u,\qquad
C_{k+1}=C_k+s\,\operatorname{unvec}(E\Delta u).}
$$

The engine stores the opposite-signed correction: it solves $J_u d=\widehat r$ and executes $u\leftarrow u-d$. These expressions are identical. In exact arithmetic a fixed scale does not change the physical Newton correction; it sets the residual units and affects the numerical tolerance and finite-difference steps.

In 3D, the declared `minor` space has 36 independent coordinates, so $J_u$ is $36\times36$. The code preserves the full rank-four tensor interface. Its orthonormal coordinates follow symmetry declarations; choosing a coordinate representation does not change the tensor equation. Major symmetry is not assumed for concentration operators or for the Jacobian. Imposing 21 coordinates would require a residual known to preserve that smaller space.

Each solve follows this sequence:

1. Seed $u$ (zero by default), reconstruct $U$, and evaluate $C$, $B$, $P_r$, $T_r$, $N$, $A_r$, and $\widehat R$.
2. Stop when every residual coordinate is finite and $\|\widehat r\|_\infty\leq\texttt{tolerance}$.
3. For `newton`, assemble $J_u$ by the analytical graph chain rule. For `newton_fd`, perturb each independent unknown coordinate and forward-difference the residual instead.
4. Solve the general linear system by LU, update $u$, and repeat. `max_iter` limits the number of unknown updates; failure is reported by the system.

For a standalone `system` the stopping measure is $\|E^T\operatorname{vec}(R)\|_\infty/s$. Both methods of the shared kernel use the relative measure $\|R\|_F/\|\mathcal H(C)\|_F$. Newton has no damping or admissibility-preserving line search, so its convergence domain must not be inferred from that of the relaxed Picard kernel.

## 8. Derivatives of the converged SCS solution

The Newton Jacobian answers how the residual changes with the trial medium. A material sensitivity answers how the **converged** stiffness changes with an external parameter. These are different derivatives.

For the physical residual $R(C_*(p),p)=0$, differentiation gives

$$
\boxed{\mathcal J\left[\frac{dC_*}{dp}\right]
=-\left.\frac{\partial R}{\partial p}\right|_C.}
$$

This uses the implicit function theorem at a differentiable root with nonsingular coordinate Jacobian. It does not differentiate the sequence of Newton iterations.

To obtain the direct external-input term, hold $C$ fixed and prescribe phase perturbations $\delta C_r$ and $\delta c_r$. For fixed shapes, $\delta B=\delta P_r=0$ in this calculation, and

$$
\delta T_r=-T_r:P_r:\delta C_r:T_r,
\qquad
\delta M=\sum_r(\delta c_rT_r+c_r\delta T_r),
$$

$$
\delta N=-N:\delta M:N,\qquad
\delta A_r=\delta T_r:N+T_r:\delta N,
$$

$$
\left.\delta R\right|_C
=-\sum_r\left(\delta c_r\,C_r:A_r+c_r\,\delta C_r:A_r+c_r C_r:\delta A_r\right).
$$

For fractions, physically admissible directions satisfy $\sum_r\delta c_r=0$ and must respect the fraction bounds. A transfer from phase $a$ to $b$ has $\delta c_a=-\eta$, $\delta c_b=\eta$. The differentiated normalization now reads

$$
\sum_r\left(\delta c_r A_r+c_r\delta A_r\right)=0.
$$

The actual implementation uses $U$ rather than $C$. Its fixed-$U$ external derivative therefore includes the changing Voigt origin:

$$
\frac{dC_V}{dp}=\sum_r\left(\frac{dc_r}{dp}C_r+c_r\frac{dC_r}{dp}\right),
$$

$$
\left.\frac{\partial\widehat R}{\partial p}\right|_U
=\frac1s\left(\mathcal J\left[\frac{dC_V}{dp}\right]
+\left.\frac{\partial R}{\partial p}\right|_C\right).
$$

The graph solves for $dU_*/dp$ and reconstructs the physical output derivative:

$$
D_U\widehat R\left[\frac{dU_*}{dp}\right]
=-\left.\frac{\partial\widehat R}{\partial p}\right|_U,
\qquad
\boxed{\frac{dC_*}{dp}=\frac{dC_V}{dp}+s\frac{dU_*}{dp}.}
$$

Substitution recovers the physical sensitivity equation above. Omitting $dC_V/dp$ in either place would break that equivalence. The declared partials in `trial()` provide these terms automatically. The scale $s$ is a fixed parameter, not a differentiation input.

For a downstream quantity $y(C_*,p)$, the graph includes both paths:

$$
\frac{dy}{dp}=\left.\frac{\partial y}{\partial p}\right|_C
+D_Cy\left[\frac{dC_*}{dp}\right].
$$

A finite-difference Newton solve does not provide analytical external-input partials. Those declarations are still required for the engine's implicit derivative requests.

## 9. Implementation and verification

| Source | Mathematical responsibility |
|---|---|
| [`self_consistent_residual.h`](../include/numsim-materials/materials/self_consistent_residual.h) | SCS callback values and the local partial maps in Section 6 |
| [`polarisation.h`](../include/numsim-materials/core/polarisation.h) | Discrete Hill value and medium derivative |
| [`tensor_space.h`](../include/numsim-materials/core/tensor_space.h) | Independent bases, projectors, packing of values and derivatives |
| [`derivatives.h`](../include/numsim-materials/core/derivatives.h) | Typed partial storage and derivative operations |
| [`property_engine.h`](../include/numsim-materials/core/property_engine.h) | Graph chain rule, Newton assembly, LU solve, and implicit sensitivities |
| [`system.h`](../include/numsim-materials/solvers/system.h) | Unknown/residual declarations and solver settings |

[`test_polarisation_derivative.cpp`](../tests/test_polarisation_derivative.cpp) checks the production polarization gradient in all 36 minor-symmetric directions against central differences, including a reference medium without major symmetry. [`test_self_consistent_system.cpp`](../tests/test_self_consistent_system.cpp) checks analytical versus finite-difference Newton, comparison with the graph Picard kernel, concentration normalization, repeated updates, iteration-limit failure, linear local partial-storage growth, and converged stiffness/fraction sensitivities through production phase relays against independently re-solved central differences. These tests cover selected examples; they do not establish global convergence or a quadrature-error bound for every microstructure.

For a derivative check of a discrete map, use identical quadrature nodes and weights at the perturbed states. Distinguish the three errors: the quadrature approximation, the nonlinear solve tolerance, and the finite-difference approximation used to verify a derivative. A correct derivative of a coarse quadrature does not establish accuracy of its underlying homogenization result.

Newton solution of a self-consistent stiffness equation has prior literature: Viktor Müller, *Micromechanical modeling of short-fiber reinforced composites* (2015), §3.4.2, pp. 46–47, describes Newton–Raphson with line search for a matrix/inclusion formulation using Hill polarization ([KIT dissertation](https://publikationen.bibliothek.kit.edu/1000048832/3663212)). That formulation differs from the normalized all-phase residual here. This documentation makes no claim that applying Newton to SCS is new.
