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


try:
    import cvxpy as cp
except ImportError:
    cp = None


@unittest.skipIf(cp is None and not os.environ.get("FEASIBLE_REQUIRE_CVXPY"), "cvxpy is not installed")
class TestSolveCvxpy(unittest.TestCase):
    """`solve_cvxpy` end to end: CVXPY compiles each problem, `feasible` solves it,
    and CVXPY reads the result back into the problem and its variables."""

    def solve(self, problem: "cp.Problem") -> float | None:
        from feasible_cvxpy import solve_cvxpy

        return solve_cvxpy(problem, executable=find_feasible_bin())

    def test_lp(self) -> None:
        y = cp.Variable(3)
        p = cp.Problem(
            cp.Maximize(10 * y[0] + 6 * y[1] + 4 * y[2]),
            [cp.sum(y) <= 100, 10 * y[0] + 4 * y[1] + 5 * y[2] <= 600, 2 * y[0] + 2 * y[1] + 6 * y[2] <= 300, y >= 0],
        )
        self.assertAlmostEqual(self.solve(p), 2200.0 / 3.0, places=5)
        self.assertEqual(p.status, cp.OPTIMAL)
        self.assertAlmostEqual(float(y.value[0]), 100.0 / 3.0, places=5)

    def test_qp_with_constant(self) -> None:
        z = cp.Variable(2)
        p = cp.Problem(cp.Minimize(cp.sum_squares(z - [1, 2]) + 3), [z[0] + z[1] == 1])
        self.assertAlmostEqual(self.solve(p), 5.0, places=5)
        self.assertAlmostEqual(float(z.value[0]), 0.0, places=5)
        self.assertAlmostEqual(float(z.value[1]), 1.0, places=5)

    def test_socp(self) -> None:
        w = cp.Variable(2)
        p = cp.Problem(cp.Minimize(w[0] + w[1]), [cp.norm(w) <= 2])
        self.assertAlmostEqual(self.solve(p), -2.0 * math.sqrt(2.0), places=4)

    def test_miqp(self) -> None:
        x = cp.Variable(2, integer=True)
        p = cp.Problem(cp.Minimize(cp.sum_squares(x - [1.4, 2.6])), [cp.sum(x) <= 3, x >= 0])
        self.assertAlmostEqual(self.solve(p), 0.52, places=5)
        self.assertEqual([round(float(v)) for v in x.value], [1, 2])

    def test_binary_knapsack(self) -> None:
        b = cp.Variable(3, boolean=True)
        p = cp.Problem(cp.Maximize(cp.sum(cp.multiply([3, 4, 5], b))), [cp.sum(cp.multiply([2, 3, 4], b)) <= 5])
        self.assertAlmostEqual(self.solve(p), 7.0, places=6)
        self.assertEqual([round(float(v)) for v in b.value], [1, 1, 0])

    def test_variable_bounds(self) -> None:
        v = cp.Variable(2, bounds=[[0, -1], [3, 2]])
        p = cp.Problem(cp.Maximize(v[0] - v[1]))
        self.assertAlmostEqual(self.solve(p), 4.0, places=6)

    def test_infeasible_and_unbounded(self) -> None:
        u = cp.Variable()
        p = cp.Problem(cp.Minimize(u), [u >= 2, u <= 1])
        self.solve(p)
        self.assertEqual(p.status, cp.INFEASIBLE)
        p = cp.Problem(cp.Minimize(u))
        self.solve(p)
        self.assertEqual(p.status, cp.UNBOUNDED)


if __name__ == "__main__":
    unittest.main()
