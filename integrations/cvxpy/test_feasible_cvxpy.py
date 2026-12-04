"""Self-contained verification tests for `feasible_cvxpy` against the `feasible` CLI."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feasible_cvxpy import MatrixProblem, solve_matrix


def find_feasible_bin() -> str:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for profile in ("release", "debug"):
        cand = os.path.join(root, "target", profile, "feasible")
        if os.path.exists(cand) and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError("build the `feasible` binary first (`cargo build --release --bin feasible`)")


class TestFeasibleCvxpyBridge(unittest.TestCase):
    def test_lp_qp_socp_and_mip(self) -> None:
        exe = find_feasible_bin()

        # 1) LP (with PDLP method): max 10x + 6y + 4z s.t. x+y+z <= 100, 10x+4y+5z <= 600, 2x+2y+6z <= 300
        lp = MatrixProblem(
            c=[10.0, 6.0, 4.0],
            var_lb=[0.0, 0.0, 0.0],
            var_ub=[math.inf, math.inf, math.inf],
            A=[[1.0, 1.0, 1.0], [10.0, 4.0, 5.0], [2.0, 2.0, 6.0]],
            row_lb=[-math.inf, -math.inf, -math.inf],
            row_ub=[100.0, 600.0, 300.0],
            maximize=True,
        )
        r_lp = solve_matrix(lp, executable=exe, method="pdlp")
        self.assertEqual(r_lp.status, "optimal")
        self.assertAlmostEqual(r_lp.objective or 0.0, 2200.0 / 3.0, places=5)

        # 2) Convex QP: min (x - 1)^2 + (y - 2)^2  s.t.  x + y <= 2 => (0.5, 1.5), obj = 0.5
        #    0.5 * (2 x^2 + 2 y^2) - 2 x - 4 y + 5
        qp = MatrixProblem(
            c=[-2.0, -4.0],
            var_lb=[-math.inf, -math.inf],
            var_ub=[math.inf, math.inf],
            A=[[1.0, 1.0]],
            row_lb=[-math.inf],
            row_ub=[2.0],
            P=[(0, 0, 2.0), (1, 1, 2.0)],
            offset=5.0,
        )
        r_qp = solve_matrix(qp, executable=exe)
        self.assertEqual(r_qp.status, "optimal")
        self.assertAlmostEqual(r_qp.objective or 0.0, 0.5, places=5)

        # 3) SOCP: min t - 3x - 4y  s.t.  ||(x, y)||_2 <= t, t <= 2 => obj = -8
        socp = MatrixProblem(
            c=[-3.0, -4.0, 1.0],
            var_lb=[-math.inf, -math.inf, 0.0],
            var_ub=[math.inf, math.inf, 2.0],
            soc_constrs=[([(0, 1.0), (1, 1.0)], 2)],
        )
        r_socp = solve_matrix(socp, executable=exe)
        self.assertEqual(r_socp.status, "optimal")
        self.assertAlmostEqual(r_socp.objective or 0.0, -8.0, places=4)

        # 4) MIP knapsack: max 8 x0 + 5 x1 + 4 x2 + 2 x3  s.t.  3 x0 + 2 x1 + 2 x2 + x3 <= 4, binary
        mip = MatrixProblem(
            c=[8.0, 5.0, 4.0, 2.0],
            var_lb=[0.0] * 4,
            var_ub=[1.0] * 4,
            A=[[3.0, 2.0, 2.0, 1.0]],
            row_lb=[-math.inf],
            row_ub=[4.0],
            integers=[0, 1, 2, 3],
            maximize=True,
        )
        r_mip = solve_matrix(mip, executable=exe)
        self.assertEqual(r_mip.status, "optimal")
        self.assertAlmostEqual(r_mip.objective or 0.0, 10.0, places=5)


if __name__ == "__main__":
    unittest.main()
