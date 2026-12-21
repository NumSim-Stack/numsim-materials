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
        source = folder / "report.json"
        source.write_text(json.dumps(doc))
        output = folder / "output"
        subprocess.run([tool, str(source), str(output)], check=True)
        rows = list(csv.DictReader((output / "cycle.csv").open()))
        assert len(rows) == 13
        for row in rows:
            f = float(row["F_11"])
            if kind == "energy_neohooke":
                expected = 2 * (f*f - 1) - 4*math.log(f) + 3.75*math.log(f)**2
            else:
                i1, i2 = f*f + 2, 2*f*f + 1
                expected = .4*(f**(-2/3)*i1 - 3) + .1*(f**(-4/3)*i2 - 3) + 25*(f-1)**2
            assert math.isclose(float(row["strain_energy"]), expected, rel_tol=1e-10, abs_tol=1e-12), row
        assert rows[4]["strain_energy"] == rows[12]["strain_energy"]
        assert float(rows[8]["strain_energy"]) == 0
        graph = json.loads((output / "graph.json").read_text())
        energy = graph[1]["outputs"]["strain_energy"]
        assert energy["supported"] and energy["convention"] == "reference_volume"
        assert energy["property"] == "law::strain_energy"
        print(kind, "13 aligned cyclic analytical energy rows passed")


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2], "energy_neohooke")
    check(sys.argv[1], sys.argv[3], "energy_mooney")
