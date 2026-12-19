import unittest

import scs_report as scs


class ScsReportTests(unittest.TestCase):
    def setUp(self):
        c = [1.] * 36
        j = [1.] * 36**2
        study = {
            "trace": {m: {"history": [1., 0.1, 0.], "iterations": 2, "C": c} for m in scs.METHODS},
            "runtime": {m: [{"contrast": x, "iterations": 2, "ms": [1.], "C": c}
                            for x in (2, 4, 6, 10, 15, 20)] for m in scs.METHODS},
            "geometry": {m: [{"ratio": x, "iterations": 2, "C": c}
                             for x in (0.25, 0.5, 1, 2, 4, 6, 8, 10)] for m in scs.METHODS},
            "gradient": {"residual": 0., "analytical": j, "hill": j,
                         "steps": [{"h": 10.**-i, "central": j, "hill": j} for i in range(1, 11)]},
            "fraction": [{"f": i / 20, "axial": 1., "transverse": 1., "analytical": c, "central": c}
                         for i in range(1, 13)],
        }
        self.data = {"order": 12, "tolerance": 1e-11, "repeats": 1, "anisotropic": study, "isotropised": study}
        self.study = study

    def test_complete_study(self):
        self.assertEqual(len(scs.validate(self.data)), 8)

    def test_matching_but_incomplete_sweeps(self):
        for method in scs.METHODS:
            self.study["geometry"][method].pop()
        with self.assertRaisesRegex(ValueError, "ratio"):
            scs.validate(self.data)

    def test_invalid_point_outside_reference_step(self):
        self.study["gradient"]["steps"][-1]["hill"] = [float("nan")] * 36**2
        with self.assertRaisesRegex(ValueError, "comparison"):
            scs.validate(self.data)

    def test_solver_continues_past_convergence(self):
        self.study["trace"]["newton"]["history"][1] = 0.
        with self.assertRaisesRegex(ValueError, "trace"):
            scs.validate(self.data)

    def test_identical_truncated_tensors(self):
        with self.assertRaisesRegex(ValueError, "comparison"):
            scs.relative([1.], [1.])
