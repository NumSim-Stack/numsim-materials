# Self-consistent homogenization · numerical validation

**Newton converged in four updates for both reference media.** Picard needed 17 updates with the anisotropic reference and 15 with the isotropised one. Picard still took less wall time across all six tested contrasts. Each Newton update assembles a full analytical Jacobian.

The [C++ study](../../reports/scs_validation.cpp) runs the production graph with two isotropic phases. The matrix has bulk modulus 3 and shear modulus 1. The inclusion has both moduli multiplied by the contrast. The reference case uses 30% inclusions, contrast 10, a spherical matrix shape and an aligned spheroid with semi-axes (4, 1, 1). Each sweep varies one parameter at a time.

Both methods start at Voigt and use the same [scaled residual](../scs-newton.md), scale 10 and full updates. The anisotropic reference uses Legendre quadrature of order 12 for both shapes. The isotropised reference uses analytical Eshelby tensors. The shared kernel uses the same graph residual with a relative stopping criterion, warm starts and a default Picard relaxation of 0.5.

## Convergence

The ordinate is the infinity norm of the scaled residual in 36 orthonormal minor-symmetric coordinates. Update zero is the initial evaluation. A report-only identity callback records the residual at each iterate. The dotted line marks the stopping tolerance of 10⁻¹¹.

![Newton drops to roundoff in four updates. Picard decreases more gradually.](convergence.svg)

## Gradient verification

At the converged correction $U$, the study prescribes $U + h H_j$ and $U - h H_j$ for each of the 36 unit basis tensors. It compares central differences against the graph derivatives of the scaled residual and the inclusion Hill tensor with respect to $U$. The latter includes the scale and the reference-medium projection. Each point is the Frobenius norm of the difference divided by the norm of the analytical matrix.

![Relative errors initially fall quadratically with step size and then rise as roundoff dominates.](gradient.svg)

At $h = 10^{-5}$ the residual Jacobian agrees to within 8.1 × 10⁻¹¹ in relative norm. The heatmaps compare all 1,296 entries. Rows are residual coordinates and columns are correction coordinates in the [graph basis](../tensor-spaces.md). The first two panels of each row share a signed scale. The absolute-error panels use a logarithmic scale with a display floor of 10⁻¹⁴.

![Analytical and central-difference Jacobians and their absolute differences for each reference.](jacobian.svg)

## Effective stiffness and implicit sensitivity

Increasing the inclusion fraction from 0.05 to 0.60 increases both constrained stiffness components. The long axis is along x₁. The separation between axial and transverse stiffness grows with the fraction.

![Effective axial and transverse stiffness versus inclusion volume fraction.](stiffness.svg)

For the derivative along the physical fraction constraint, the graph subtracts the matrix-fraction sensitivity from the inclusion-fraction sensitivity. Each circle uses two fresh Newton solves at $f \pm 10^{-4}$ with the matrix fraction set to $1-f$ in each solve. The plot shows the axial component. The regression check compares the entire stiffness derivative.

![The axial implicit derivative follows the markers from independently re-solved central differences.](sensitivity.svg)

## Solver cost and shape dependence

The curves show median wall time on a logarithmic scale over five solves after one warm-up. Isotropised Picard reuses the two analytical Eshelby coefficients and needs no Jacobian. Shading spans the observed minimum and maximum. Each timed update starts again at Voigt and excludes graph construction, trace recording and post-solve sensitivities. These Linux GCC 14 measurements used `-O3` on a shared machine. Small differences between adjacent contrasts may reflect timing noise. Timing never determines pass or failure.

![Wall time per solve versus stiffness contrast for Newton and Picard.](runtime.svg)

The aspect ratio is the semi-axis along x₁ divided by the transverse semi-axis. Values below one give an oblate inclusion and values above one give a prolate inclusion. Across this sweep Newton took three or four updates. Anisotropic Picard took 23 at aspect ratio 10.

![Solver updates to tolerance as the inclusion aspect ratio varies from 0.25 to 10.](geometry.svg)

## Numerical checks

| Relative Frobenius error | Anisotropic | Isotropised | Limit |
| --- | ---: | ---: | ---: |
| Newton vs Picard stiffness, maximum over baseline, contrast and shape cases | 1.32e-11 | 1.53e-11 | 1e-8 |
| Residual Jacobian at h = 1e-5 | 8.09e-11 | 1.55e-11 | 1e-7 |
| Inclusion Hill gradient at h = 1e-5 | 3.10e-10 | 3.78e-11 | 1e-7 |
| Implicit fraction sensitivity, maximum over 12 fractions | 2.43e-8 | 2.16e-8 | 1e-6 |

The comparisons establish consistency of the sampled discrete equations. They do not establish global convergence or bound the quadrature error against the continuum solution.

## Reproduce the report

From the repository root, use a supported C++23 compiler, CMake and Python with NumPy and Matplotlib.

```sh
cmake -S . -B build-scs -DCMAKE_BUILD_TYPE=Release -DNUMSIM_MATERIALS_BUILD_REPORTS=ON
cmake --build build-scs --target scs_validation
python3 reports/scs_report.py --tool build-scs/reports/scs_validation --out build-scs/validation
```

Open `build-scs/validation/index.html` for the standalone report. The output directory also contains seven SVG figures and `data.json` with the traces, full matrices in column-major order, sensitivities and individual timings. Use `--data build-scs/validation/data.json` in place of `--tool ...` to replot a saved run.

For numerical checks alone, use `--check` in place of `--out ...`. With tests and report tests enabled, CTest runs this as `report_scs_validation`. The check uses one timed repetition and requires only NumPy.
