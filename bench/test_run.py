"""Exercise saved benchmark reports through the same CLI used in CI."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class BenchmarkTest(unittest.TestCase):
    def replay(self, *runs, status="optimal", solver="ours", **checks):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                residuals = dict(row_viol=0, bound_viol=0)
                residuals.update(checks)
                writer.writerow("instance solver status objective wall_time exit_code note known_opt check rel_err".split() + list(residuals))
                for name, value in runs:
                    writer.writerow([name, solver, status, value, 1, 0, "", "", "ok", "", *residuals.values()])
            return subprocess.run(
                [sys.executable, "-I", str(Path(__file__).with_name("run.py")),
                 "--summarize", str(path), "--require-solved" if solver == "ours" else "--strict"],
                capture_output=True, text=True, check=False,
            )

    def test_seeds_are_separate_and_rechecked(self):
        result = self.replay(("afiro#0", -464.753142857), ("afiro#1", 0))
        self.assertIn("| ours | 1 | 0 | 1 |", result.stdout)
        self.assertEqual(result.returncode, 1)
        self.assertIn("afiro#1", result.stderr)

    def test_feasible_must_include_the_objective_constant(self):
        # HS21 has optimum -99.96 and an objective row RHS of 100.
        result = self.replay(("HS21", 0.04))
        self.assertEqual(result.returncode, 1)
        self.assertIn("WRONG", result.stderr)

    def test_impossible_model_rejects_an_optimal_claim(self):
        result = self.replay(("neos859080", 0))
        self.assertIn("WRONG", result.stderr)

    def test_duplicate_does_not_hide_an_error(self):
        result = self.replay(("afiro", 0), ("afiro", -464.753142857))
        self.assertEqual(result.returncode, 1)
        self.assertIn("duplicate", result.stderr)

    def test_matching_objective_does_not_excuse_invalid_primal(self):
        for key in ("row_viol", "bound_viol"):
            for value in (1.1e-6, -1, "", "nan", "inf"):
                with self.subTest(key=key, value=value):
                    result = self.replay(("afiro", -464.753142857), **{key: value})
                    self.assertEqual(result.returncode, 1)
                    self.assertIn(key, result.stdout)
                    self.assertIn("WRONG", result.stderr)

    def test_integrality_required_for_mip(self):
        for value in ("", 0.25, 1e-6):
            with self.subTest(value=value):
                result = self.replay(("flugpl", 1201500), int_viol=value)
                self.assertEqual(result.returncode, 0 if value == 1e-6 else 1)

    def test_infeasible_requires_no_primal(self):
        result = self.replay(("bgdbg1-infeas", ""), status="infeasible", row_viol="", bound_viol="")
        self.assertEqual(result.returncode, 0)

    def test_other_solvers_do_not_supply_feasible_diagnostics(self):
        result = self.replay(("afiro", -464.753142857), solver="highs", row_viol="", bound_viol="")
        self.assertEqual(result.returncode, 0)

    def test_empty_selection_fails(self):
        self.assertNotEqual(self.replay().returncode, 0)

    def test_known_optimum_passes(self):
        self.assertEqual(self.replay(("afiro", -464.753142857)).returncode, 0)


if __name__ == "__main__":
    unittest.main()
