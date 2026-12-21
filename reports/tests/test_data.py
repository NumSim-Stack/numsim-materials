import pathlib
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from numsim_report import data


class CsvTest(unittest.TestCase):
    def test_reads_columns_as_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "a.csv"
            p.write_text("step,x\n0,1.5\n1,nan\n")
            cols = data.read_csv(p)
        np.testing.assert_array_equal(cols["step"], [0, 1])
        self.assertTrue(np.isnan(cols["x"][1]))

    def test_energy_keeps_cyclic_order_and_failed_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "energy.csv"
            p.write_text("step,F_11,strain_energy,converged\n0,1,0,1\n1,1.1,2,1\n2,1,0,1\n3,1.1,nan,0\n")
            cols = data.read_csv(p)
        np.testing.assert_array_equal(cols["F_11"], [1, 1.1, 1, 1.1])
        np.testing.assert_array_equal(cols["strain_energy"][:3], [0, 2, 0])
        self.assertTrue(np.isnan(cols["strain_energy"][-1]))
        self.assertEqual(len(cols["strain_energy"]), len(cols["step"]))

    def test_invariants(self):
        cols = {"stress_" + c: np.zeros(1) for c in data.COMPONENTS}
        cols["stress_11"] = np.array([3.0])
        data.with_invariants(cols)
        self.assertAlmostEqual(cols["p"][0], 1.0)
        self.assertAlmostEqual(cols["q"][0], 3.0)


class LabelTest(unittest.TestCase):
    def test_tensor_components_become_symbols(self):
        self.assertEqual(data.pretty_label("strain_11"), "ε₁₁")
        self.assertEqual(data.pretty_label("stress_12"), "σ₁₂")
        self.assertEqual(data.pretty_label("eps_p_22"), "eps_p_22")
        self.assertEqual(data.pretty_label("q"), "q")


class RunToolTest(unittest.TestCase):
    def run_fake(self, code: int) -> data.RunOutput:
        def fake_tool(args):
            out = args[2]
            (out / "resolved.json").write_text('{"cases": [{"name": "c"}, {"name": "ok"}, {"name": "e"}]}')
            (out / "graph.json").write_text("[]")
            head = "step,converged,stress_11,stress_22,stress_33,stress_12,stress_13,stress_23\n"
            unloaded = "0,1,0,0,0,0,0,0\n"
            (out / "c.csv").write_text(head + unloaded + "1,0,nan,nan,nan,nan,nan,nan\n")
            (out / "ok.csv").write_text(head + unloaded + "1,1,3,0,0,0,0,0\n")
            (out / "e.csv").write_text(head)
            for name in ("c", "ok", "e"):
                (out / f"{name}_iterations.csv").write_text("step,iteration,residual\n")
            return data.subprocess.CompletedProcess(args, code)

        with patch.object(data.subprocess, "run", fake_tool):
            return data.run_tool("material_report", pathlib.Path("report.json"))

    def test_a_case_that_did_not_converge_loads_what_it_recorded(self):
        run = self.run_fake(1)
        self.assertFalse(run.converged)
        self.assertEqual(sorted(run.cases), ["c", "ok"], "e recorded no step")
        np.testing.assert_array_equal(run.cases["c"].columns["converged"], [1, 0])
        self.assertAlmostEqual(run.cases["ok"].columns["q"][1], 3.0)

    def test_input_errors_and_other_exit_codes_raise(self):
        for code in (2, 3):
            with self.subTest(code=code), self.assertRaisesRegex(data.ToolError, f"exit code {code}"):
                self.run_fake(code)
