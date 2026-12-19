"""Validate the SCS graph data and render a self-contained HTML report."""
import argparse
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from numsim_report import html

REFERENCES = ("anisotropic", "isotropised")
METHODS = ("newton", "picard")
COLORS = ("#006c73", "#c25022")


def relative(actual, reference, size=36):
    a, b = np.asarray(actual, float), np.asarray(reference, float)
    if a.shape != (size,) or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid comparison data")
    norm = np.linalg.norm(b)
    error = np.linalg.norm(a - b)
    if not norm or not math.isfinite(norm) or not math.isfinite(error):
        raise ValueError("Invalid comparison norm")
    return error / norm


def check_axis(points, name, expected):
    values = np.asarray([v[name] for v in points], float)
    if values.shape != (len(expected),) or not np.allclose(values, expected, rtol=1e-12, atol=0):
        raise ValueError(f"Incomplete or invalid {name} sweep")


def validate(data):
    if any(type(data[k]) is not int or data[k] < 1 for k in ("order", "repeats")):
        raise ValueError("Invalid quadrature order or repeat count")
    if not math.isfinite(data["tolerance"]) or data["tolerance"] <= 0:
        raise ValueError("Invalid solver tolerance")
    rows = []
    for key in REFERENCES:
        d = data[key]
        for method in METHODS:
            trace = d["trace"][method]
            history = np.asarray(trace["history"], float)
            if (type(trace["iterations"]) is not int or history.ndim != 1 or history.size < 2
                    or history.size != trace["iterations"] + 1
                    or not np.isfinite(history).all() or np.any(history[:-1] <= data["tolerance"])
                    or not 0 <= history[-1] <= data["tolerance"]):
                raise ValueError(f"{key} {method} trace inconsistent with the stopping criterion")
        if not math.isclose(d["trace"]["newton"]["history"][0], d["trace"]["picard"]["history"][0]):
            raise ValueError("Different initial residuals")
        agreement = [relative(d["trace"]["newton"]["C"], d["trace"]["picard"]["C"])]
        for study, axis, grid in (("runtime", "contrast", [2, 4, 6, 10, 15, 20]),
                                  ("geometry", "ratio", [0.25, 0.5, 1, 2, 4, 6, 8, 10])):
            newton, picard = (d[study][m] for m in METHODS)
            for points in (newton, picard):
                check_axis(points, axis, grid)
                if any(type(v["iterations"]) is not int or v["iterations"] < 1 for v in points):
                    raise ValueError(f"Invalid {study} iteration count")
            agreement.extend(relative(a["C"], b["C"]) for a, b in zip(newton, picard))
        for method in METHODS:
            for v in d["runtime"][method]:
                if len(v["ms"]) != data["repeats"] or not all(math.isfinite(t) and t > 0 for t in v["ms"]):
                    raise ValueError("Missing or invalid timing samples")
        g = d["gradient"]
        if (not 0 <= g["residual"] <= data["tolerance"]
                or len(g["analytical"]) != 36**2 or len(g["hill"]) != 36**2):
            raise ValueError("Jacobian must be sampled at the converged correction")
        check_axis(g["steps"], "h", np.logspace(-1, -10, 10))
        check_axis(d["fraction"], "f", 0.05 * np.arange(1, 13))
        for point in d["fraction"]:
            if not all(math.isfinite(point[k]) for k in ("axial", "transverse")):
                raise ValueError("Non-finite effective stiffness")
        # Validate every plotted point, including when --check skips rendering.
        errors = [(relative(v["central"], g["analytical"], 36**2), relative(v["hill"], g["hill"], 36**2))
                  for v in g["steps"]]
        at_step = errors[4]  # 10^-5
        sensitivity = max(relative(v["central"], v["analytical"]) for v in d["fraction"])
        for name, value, limit in (("Newton vs Picard", max(agreement), 1e-8),
                                   ("Residual Jacobian at h = 10⁻⁵", at_step[0], 1e-7),
                                   ("Hill gradient at h = 10⁻⁵", at_step[1], 1e-7),
                                   ("Fraction sensitivity", sensitivity, 1e-6)):
            if not value <= limit:
                raise ValueError(f"{key} {name}: {value:.3e} exceeds {limit:.0e}")
            rows.append([key.capitalize(), name, f"{value:.2e}", f"{limit:.0e}"])
    return rows


def figures(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a6b6bf", "axes.labelcolor": "#354c60",
                         "axes.titleweight": "bold", "axes.titlepad": 12,
                         "axes.axisbelow": True, "text.color": "#173247",
                         "xtick.color": "#40576b", "ytick.color": "#40576b",
                         "legend.frameon": False, "legend.fontsize": 9,
                         "lines.linewidth": 2, "lines.markersize": 5,
                         "svg.fonttype": "none", "svg.hashsalt": "scs"})
    for name in ("convergence", "gradient", "stiffness", "sensitivity", "runtime", "geometry"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
        for ax, ref in zip(axes, REFERENCES):
            d = data[ref]
            ax.set_title(ref.capitalize() + " reference", loc="left")
            ax.grid(axis="y", color="#dde6ec", linewidth=0.8)
            if name == "gradient":
                g = d["gradient"]
                h = [v["h"] for v in g["steps"]]
                errors = [relative(v["central"], g["analytical"], 36**2) for v in g["steps"]]
                ax.loglog(h, errors, "o-", color=COLORS[0], label="Residual Jacobian")
                hill = [relative(v["hill"], g["hill"], 36**2) for v in g["steps"]]
                ax.loglog(h, hill, "s-", color=COLORS[1], label="Hill gradient")
                ax.loglog(h[:5], hill[0] * 4 * (np.array(h[:5]) / h[0])**2, "--", color="#6a7790", label="Quadratic guide")
                ax.set(xlabel="Perturbation h", ylabel="Relative Frobenius error")
                ax.legend(loc="upper left")
            elif name in ("stiffness", "sensitivity"):
                points = d["fraction"]
                x = [v["f"] for v in points]
                if name == "stiffness":
                    for k, label, c, marker in zip(("axial", "transverse"), ("Axial  C₁₁₁₁", "Transverse  C₂₂₂₂"), COLORS, "os"):
                        ax.plot(x, [v[k] for v in points], marker+"-", color=c, label=label)
                    ax.set_ylabel("Stiffness / matrix shear modulus")
                else:
                    ax.plot(x, [v["analytical"][0] for v in points], color=COLORS[0], label="Implicit derivative")
                    ax.plot(x, [v["central"][0] for v in points], "o", mfc="white", mec=COLORS[1], mew=1.5, label="Re-solved differences")
                    ax.set_ylabel("Axial stiffness derivative  dC₁₁₁₁ / df")
                ax.set_xlabel("Inclusion volume fraction f")
                ax.legend(loc="upper left")
            else:
                for method, color, marker in zip(METHODS, COLORS, "os"):
                    if name == "convergence":
                        trace = d["trace"][method]
                        ax.semilogy(np.maximum(trace["history"], 1e-16), marker+"-", color=color,
                                    label=f"{method.capitalize()}  ·  {trace['iterations']} updates")
                        ax.set(xlabel="Update number", ylabel="Scaled residual, infinity norm")
                        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                    elif name == "runtime":
                        points = d[name][method]
                        x = [v["contrast"] for v in points]
                        times = np.asarray([v["ms"] for v in points])
                        ax.plot(x, np.median(times, axis=1), marker+"-", color=color, label=method.capitalize())
                        ax.fill_between(x, times.min(axis=1), times.max(axis=1), color=color, alpha=0.12)
                        ax.set(xlabel="Stiffness contrast", ylabel="Wall time per solve (ms)")
                    else:
                        x = [v["ratio"] for v in d[name][method]]
                        ax.semilogx(x, [v["iterations"] for v in d[name][method]], marker+"-",
                                    color=color, label=method.capitalize())
                        ax.set_xticks(x, [f"{v:g}" for v in x])
                        ax.minorticks_off()
                        ax.set(xlabel="Spheroid aspect ratio", ylabel="Updates to tolerance")
                if name == "convergence":
                    ax.axhline(data["tolerance"], color="#667885", ls=":", lw=1.5, label="Tolerance")
                elif name == "geometry":
                    ax.set_ylim(bottom=0)
                    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
                else:
                    ax.set_yscale("log")
                    ax.set_xticks(x)
                ax.legend()
        low, high = zip(*(ax.get_ylim() for ax in axes))
        for ax in axes:
            ax.set_ylim(min(low), max(high))
        yield name, fig
        plt.close(fig)

    fig, grid = plt.subplots(2, 3, figsize=(11, 7.3), layout="constrained")
    for row, ref in zip(grid, REFERENCES):
        g = data[ref]["gradient"]
        fd = next(v["central"] for v in g["steps"] if math.isclose(v["h"], 1e-5))
        a, b = [np.asarray(v).reshape((36, 36), order="F") for v in (g["analytical"], fd)]
        limit = np.max(np.abs([a, b]))
        for ax, z, title in zip(row, (a, b, np.abs(a-b)), ("Analytical", "Central difference", "Absolute error")):
            ax.set_title(title, fontsize=11)
            ax.set(xticks=[0, 11, 23, 35], yticks=[0, 11, 23, 35],
                   xticklabels=[1, 12, 24, 36], yticklabels=[1, 12, 24, 36])
            if ax is row[2]:
                err = ax.imshow(np.maximum(z, 1e-14), norm=LogNorm(1e-14, 1e-7), cmap="magma", interpolation="nearest")
            else:
                values = ax.imshow(z, vmin=-limit, vmax=limit, cmap="RdBu_r", interpolation="nearest")
        row[0].set_ylabel(ref.capitalize() + "\nResidual coordinate")
        fig.colorbar(values, ax=row[:2], shrink=0.83, aspect=24)
        fig.colorbar(err, ax=row[2], shrink=0.83, aspect=24)
    fig.supxlabel("Correction coordinate", fontsize=10)
    yield "jacobian", fig
    plt.close(fig)


CAPTIONS = {
    "convergence": ("How quickly does the residual fall?",
                    "Both methods start at Voigt. Update zero is the initial residual. The dotted line marks "
                    "the stopping tolerance. Values below 10⁻¹⁶ are drawn at that floor."),
    "gradient": ("How accurate are the analytical gradients?",
                 "Each point compares all 36 columns against central differences at the solved correction U. "
                 "The inclusion Hill derivative includes the reference projection and scaling. The dashed line "
                 "shows the expected second-order slope. Small steps amplify roundoff."),
    "jacobian": ("Where do the Jacobian entries differ?",
                 "Rows are residual components and columns are perturbations in the graph’s orthonormal "
                 "minor-symmetric basis. Each pair uses a common signed scale. Absolute errors at h = 10⁻⁵ "
                 "use a logarithmic scale with a display floor of 10⁻¹⁴."),
    "stiffness": ("How does the inclusion fraction change the response?",
                  "The stiff spheroid’s long axis is x₁. The curves show constrained axial and transverse "
                  "stiffness components for unit matrix shear modulus."),
    "sensitivity": ("Does the implicit derivative predict the change in stiffness?",
                    "Lines show the implicit axial derivative. Each circle uses independent Newton solutions "
                    "at f ± 10⁻⁴ with matrix fraction 1 − f. The checks above use the full stiffness tensor."),
    "runtime": ("What does a converged solve cost?",
                "Median wall time on a log scale after one warm-up, with the observed range shaded. Each update starts at "
                "Voigt. Setup, trace recording and post-solve sensitivities are excluded. Timings depend on the machine."),
    "geometry": ("Does inclusion shape change the iteration count?",
                 "The aspect ratio is the semi-axis along x₁ divided by the transverse semi-axis. "
                 "Ratios below one are oblate, one is spherical and ratios above one are prolate."),
}


def render(data, checks, out):
    images = {}
    for key, fig in figures(data):
        png = io.BytesIO()
        fig.savefig(png, format="png", dpi=150)
        images[key] = html.data_uri(png.getvalue())
        svg = io.StringIO()
        fig.savefig(svg, format="svg", metadata={"Date": None})
        lines = (line.rstrip() for line in svg.getvalue().splitlines())
        (out / f"{key}.svg").write_text("\n".join(lines) + "\n", encoding="utf-8")
    counts = [data[ref]["trace"][method]["iterations"] for ref in REFERENCES for method in METHODS]
    model = ("The isotropised reference uses analytical Eshelby tensors."
             if data.get("isotropised_model") == "analytical_eshelby"
             else "The data file does not identify the isotropised evaluation method.")
    body = (f"<p>At 30% inclusions, Newton took <strong>{counts[0]} updates</strong> and Picard took "
            f"<strong>{counts[1]}</strong> in the anisotropic reference. For the isotropised reference, "
            f"the counts were <strong>{counts[2]} and {counts[3]}</strong>. See the timing study for the cost per solve.</p>"
            "<p>The matrix has bulk modulus 3 and shear modulus 1. Both inclusion moduli are multiplied by "
            "the contrast (default 10). The matrix shape is a sphere and the inclusion is an aligned spheroid "
            f"(default aspect ratio 4). The anisotropic reference uses Legendre order {data['order']}. "
            f"{model} Both solvers use scale 10 and "
            f"tolerance {data['tolerance']:.0e}. Picard uses full steps. Timing repetitions per case: {data['repeats']}.</p>"
            "<h2>Numerical checks</h2><p>Relative Frobenius errors for this discrete model. Solver agreement "
            "is the maximum over the baseline, contrast and shape sweeps. Sensitivity errors are maxima over "
            "the fraction sweep. These checks do not bound continuum quadrature error.</p>")
    body += html.table(["Reference", "Comparison", "Relative error", "Limit"], checks, [2, 3])
    for key, (title, caption) in CAPTIONS.items():
        body += (f'<h2>{title}</h2><figure><figcaption>{caption}</figcaption>'
                 f'<img alt="{title}" src="{images[key]}"></figure>')
    (out / "index.html").write_text(html.page("Self-consistent scheme • Newton and gradient validation", body),
                                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tool", type=Path, help="Path to the scs_validation executable")
    source.add_argument("--data", type=Path, help="Replot an existing data.json")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Run the numerical checks without plotting")
    action.add_argument("--out", type=Path, help="Output directory for HTML, data and figures")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        path = args.data or Path(work, "data.json")
        if args.tool:
            subprocess.run([args.tool.resolve(), path, "1" if args.check else "5"], check=True)
        data = json.loads(path.read_text(encoding="utf-8"))
        checks = validate(data)
        for row in checks:
            print("  ".join(row))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            if path.resolve() != (args.out / "data.json").resolve():
                (args.out / "data.json").write_bytes(path.read_bytes())
            render(data, checks, args.out)


if __name__ == "__main__":
    main()
