"""Exercise saved benchmark reports through the same CLI used in CI."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class BenchmarkTest(unittest.TestCase):
    def replay(self, *runs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow("instance solver status objective wall_time exit_code note known_opt check rel_err".split())
                for name, value, *status in runs:
                    writer.writerow([name, "ours", status[0] if status else "optimal", value, 1, 0, "", "", "ok", ""])
            return subprocess.run(
                [sys.executable, "-I", str(Path(__file__).with_name("run.py")),
                 "--summarize", str(path), "--require-solved"],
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

    def test_timeout_with_a_candidate_is_not_a_proof(self):
        result = self.replay(
            ("markshare_4_0#0", 1, "time_limit"),
            ("markshare_4_0#1", 3, "time_limit"),
            ("markshare_4_0#2", "", "time_limit"),
            ("markshare_4_0#3", "nan", "time_limit"),
            ("neos859080", "", "infeasible"),
        )
        self.assertIn("| ours | 2/4 | 1/4 |", result.stdout)
        self.assertIn("| ours | 1 | 4 | 0 |", result.stdout)
        self.assertEqual(result.returncode, 1)

    def test_empty_selection_fails(self):
        self.assertNotEqual(self.replay().returncode, 0)

    def test_known_optimum_passes(self):
        self.assertEqual(self.replay(("afiro", -464.753142857)).returncode, 0)


if __name__ == "__main__":
    unittest.main()
