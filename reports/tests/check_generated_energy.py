"""Integration check: TOOL NEO_PLUGIN MOONEY_PLUGIN (types energy_neohooke/energy_mooney).

Build plugins from numsim-codegen's examples/matlaw with their default parameters.
The report must evaluate compiled properties; this check never integrates stress.
"""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def check(tool, plugin, kind):
    with tempfile.TemporaryDirectory(prefix="generated-energy-") as temporary:
        folder = Path(temporary)
        doc = {"plugins": [str(Path(plugin).resolve())],
               "model": {"materials": [
                   {"type": "external_deformation_gradient_source", "name": "F"},
                   {"type": kind, "name": "law", "deformation_gradient_source": "F"}]},
               "point": {"deformation_gradient_source": "F", "stress_source": "law"},
               "record": {"strain_energy": "law::strain_energy"},
               "cases": [{"name": "cycle", "direction": [1, 0, 0, 0, 0, 0],
                          "path": [0, 1, 0, 1], "scale": 0.1, "steps": 4, "tangent_every": 0}]}
        template = doc["cases"][0]
        for name, direction in [("shear", [0, 0, 0, 1, 0, 0, 0, 0, 0]),
                                ("biaxial", [1, 1, 0, 0, 0, 0]),
                                ("hydrostatic", [1, 1, 1, 0, 0, 0])]:
            doc["cases"].append(dict(template, name=name, direction=direction))
        doc["cases"].append(dict(template, name="mixed", control="uniaxial_stress"))
        source = folder / "report.json"
        source.write_text(json.dumps(doc))
        output = folder / "output"
        subprocess.run([tool, str(source), str(output)], check=True)
        for case in doc["cases"]:
            with (output / (case["name"] + ".csv")).open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 13
            for row in rows:
                f = [[float(row[f"F_{i+1}{j+1}"]) for j in range(3)] for i in range(3)]
                c = [[sum(f[k][i]*f[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
                i1 = sum(c[i][i] for i in range(3))
                i2 = (i1*i1 - sum(v*v for line in c for v in line))/2
                j = sum(f[0][i]*(f[1][(i+1)%3]*f[2][(i+2)%3] - f[1][(i+2)%3]*f[2][(i+1)%3]) for i in range(3))
                if kind == "energy_neohooke":
                    expected = 2*(i1-3) - 4*math.log(j) + 3.75*math.log(j)**2
                else:
                    expected = .4*(j**(-2/3)*i1-3) + .1*(j**(-4/3)*i2-3) + 25*(j-1)**2
                assert math.isclose(float(row["strain_energy"]), expected, rel_tol=1e-9, abs_tol=1e-12), row
            assert math.isclose(float(rows[4]["strain_energy"]), float(rows[12]["strain_energy"]), abs_tol=1e-12)
            assert abs(float(rows[8]["strain_energy"])) < 1e-12
        graph = json.loads((output / "graph.json").read_text())
        energy = graph[1]["outputs"]["strain_energy"]
        assert energy["supported"] and energy["convention"] == "reference_volume"
        assert energy["property"] == "law::strain_energy"
        doc["point"]["max_iter"] = 0
        doc["cases"] = [dict(template, name="partial", control="uniaxial_stress")]
        source.write_text(json.dumps(doc))
        failed_output = folder / "partial"
        result = subprocess.run([tool, str(source), str(failed_output)])
        assert result.returncode == 1
        with (failed_output / "partial.csv").open() as stream:
            partial = list(csv.DictReader(stream))
        assert len(partial) == 2 and partial[-1]["converged"] == "0"
        assert math.isnan(float(partial[-1]["strain_energy"]))
        print(kind, "65 cyclic analytical rows across 5 paths and aligned partial failure passed")


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2], "energy_neohooke")
    check(sys.argv[1], sys.argv[3], "energy_mooney")
