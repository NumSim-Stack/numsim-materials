"""Compare a real CalculiX C3D8 result with the generated law's material point."""

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    ccx, plugin = map(Path, sys.argv[1:])
    stretch = 1.2
    nodes = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
             (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
    commands = ["*NODE, NSET=NALL"]
    commands.extend(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(nodes, 1))
    commands.extend([
        "*ELEMENT, TYPE=C3D8, ELSET=EALL", "1, 1, 2, 3, 4, 5, 6, 7, 8",
        "*MATERIAL, NAME=@FINITE_NCG_UMAT", "*USER MATERIAL, CONSTANTS=1", "0.",
        "*SOLID SECTION, ELSET=EALL, MATERIAL=@FINITE_NCG_UMAT",
        "*STEP, NLGEOM", "*STATIC", "0.25, 1.0", "*BOUNDARY",
    ])
    commands.extend(f"{i}, 1, 1, {(stretch - 1) * x}" for i, (x, _, _) in enumerate(nodes, 1))
    commands.extend(["NALL, 2, 3, 0.", "*EL PRINT, ELSET=EALL", "S", "*END STEP"])
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(plugin.parent), env.get("LD_LIBRARY_PATH"))))
    env["OMP_NUM_THREADS"] = "1"
    env["LC_ALL"] = "C"
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "cube.inp").write_text("\n".join(commands) + "\n")
        solved = subprocess.run([ccx, "-i", "cube"], cwd=root, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        if solved.returncode or "Job finished" not in solved.stdout:
            raise RuntimeError(solved.stdout)
        blocks = (root / "cube.dat").read_text().split(" stresses ")
    assert len(blocks) > 1, "CalculiX wrote no integration-point stresses"
    header, *lines = blocks[-1].strip().splitlines()
    assert math.isclose(float(header.rsplit(maxsplit=1)[-1]), 1.0), header
    points = [line.split() for line in lines if line.strip()]
    assert len(points) == 8, points

    # For F=diag(stretch, 1, 1), P = mu F + (lambda log(J) - mu) F^-T.
    # This is the closed form of the same law compared against direct P in
    # the C++ ABI test. CalculiX writes Cauchy stresses in its .dat results.
    mu, lame = 4.0, 7.5
    log_term = lame * math.log(stretch)
    expected = ((mu * (stretch * stretch - 1.0) + log_term) / stretch,
                log_term / stretch, log_term / stretch, 0., 0., 0.)
    max_error = 0.0
    for point in points:
        assert len(point) == 8, point
        actual = [float(value) for value in point[2:]]
        max_error = max(max_error, *(abs(a - b) for a, b in zip(actual, expected)))
        assert all(math.isclose(a, b, rel_tol=2e-6, abs_tol=1e-8) for a, b in zip(actual, expected)), (actual, expected)
    print(f"Eight integration points at stretch {stretch}; maximum stress error {max_error:.3g}")


if __name__ == "__main__":
    main()
