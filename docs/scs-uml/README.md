# Self-consistent homogenisation in the property graph

## Class diagram

![Kernel ownership, private graph and reference implementations](classes.svg)

A filled diamond marks ownership at the diamond end. Hollow triangles point to the base class or interface. Dashed arrows show a dependency or interface implementation. The diagram omits template parameters and unrelated material base classes.

Both [global](../../include/numsim-materials/materials/mean_field_composite_global.h) and [local](../../include/numsim-materials/materials/mean_field_strain.h) consumers select a kernel through the registry. Each owns its own instance. Binding the [SCS kernel](../../include/numsim-materials/mean_field/self_consistent_kernel.h) builds a private graph. The context owns the nodes. The graph keeps pointers to their properties for repeated updates.

## Activity diagram

![Shared trial, medium, residual and convergence check with distinct Newton and Picard steps](solve.svg)

The first solve starts at the Voigt stiffness. Later solves use the last converged effective stiffness, expressed as a correction to the current Voigt average. A failed inner update reverts the private context and preserves the previous successful estimate. The outer property engine discovers the optional `initial_guess_cache` interface at finalisation. An outer reset or history restore clears the estimate without rebuilding the graph. A UMAT thread can therefore reuse its context across integration points without passing one point’s initial guess to another.

* With `"reference": "isotropised"`, the [residual](../../include/numsim-materials/materials/self_consistent_residual.h) projects the trial stiffness onto bulk and shear moduli. Both the reference stiffness and Hill tensors depend directly on these two scalars. Each fixed shape supplies two [analytical Eshelby coefficients](../../include/numsim-materials/mean_field/eshelby_polarisation.h) at binding.
* With `"reference": "anisotropic"`, the trial stiffness is the reference. The Hill tensors and their requested derivatives use the same integration nodes.
* With `"method": "picard"` (default), the private graph skips partial declarations and uses relaxation 0.5 by default. With `"method": "newton"`, the engine assembles the Jacobian in 36 minor-symmetric coordinates. Both use the same relative residual test. The iteration budget counts residual evaluations, including the initial one.

## Sequence diagram

```mermaid
sequenceDiagram
    participant E as Outer property engine
    participant M as Global composite or strain localisation
    participant K as SCS kernel
    participant G as Private graph
    opt Concentrations require evaluation
        E->>M: Run concentration callback with phase properties
        M->>K: concentrations(phases, A)
        K->>G: Set phase data and correction, then update()
        loop Until convergence or cutback
            G->>G: Evaluate trial, reference, A and residual
            opt Another step required
                G->>G: Apply Newton or Picard step
            end
        end
        G-->>K: Converged solution
        K-->>M: Phase concentration tensors
    end
    alt Global composite
        M-->>E: Effective tangent and concentrations
    else Local strain
        E->>M: Apply concentrations to the macro strain increment
        M-->>E: Updated phase strains
        E->>E: Update phase constitutive laws and average responses
    end
```

With constant phase inputs the outer graph can compute concentrations once. Changing tangents or fractions require fresh concentrations. Local damage and plasticity histories belong to the phase models. The private SCS iteration solves for stiffness.

The [standalone system](../scs-newton.md) exposes the correction and residual to the surrounding graph. Its optional implicit sensitivities differentiate the converged solution with respect to a parameter. They are separate from the Jacobian used for a Newton step. The [validation plots](../scs-validation/README.md) use this standalone configuration.

## Regeneration

Run Graphviz in this directory. GitHub renders the sequence diagram from the Markdown source.

```sh
dot -Tsvg classes.dot -o classes.svg
dot -Tsvg solve.dot -o solve.svg
```
