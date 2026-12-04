"""Use the `feasible` solver from PuLP.

    from feasible_pulp import FEASIBLE
    prob.solve(FEASIBLE(timeLimit=60))

The model is written as an MPS file (with neutral column names, so any
PuLP variable name works), solved by the `feasible` command
(on the PATH, or given with `path=`), and the solution read back. Copy this
file next to your code; it only needs PuLP.
"""

import os
import subprocess

from pulp import LpAffineExpression, constants
from pulp.apis.core import LpSolver_CMD, PulpSolverError


class FEASIBLE(LpSolver_CMD):
    """The feasible LP/MIP solver (https://github.com/cgaray/feasible)."""

    name = "FEASIBLE"

    def __init__(
        self,
        mip=True,
        msg=True,
        timeLimit=None,
        gapRel=None,
        threads=None,
        method=None,
        exact=False,
        path=None,
        keepFiles=False,
        options=None,
    ):
        """
        :param bool mip: if False, solve the LP relaxation
        :param bool msg: show the solver's progress
        :param float timeLimit: seconds before stopping with the best solution found
        :param float gapRel: relative MIP gap at which to stop
        :param int threads: threads to use (default: all cores)
        :param str method: LP method ('auto', 'barrier', 'pdlp')
        :param bool exact: if True, solve in exact rational arithmetic (`--exact`)
        :param str path: the feasible executable (default: `feasible` on the PATH)
        :param list options: further command-line options, e.g. ["--no-presolve"]
        """
        LpSolver_CMD.__init__(
            self,
            mip=mip,
            msg=msg,
            timeLimit=timeLimit,
            gapRel=gapRel,
            threads=threads,
            path=path,
            keepFiles=keepFiles,
            options=options,
        )
        self.method = method
        self.exact = exact

    def defaultPath(self):
        return self.executableExtension("feasible")

    def available(self):
        return self.executable(self.path)

    def actualSolve(self, lp):
        if not self.executable(self.path):
            raise PulpSolverError("feasible: executable not found: " + str(self.path))
        tmp_mps, tmp_sol = self.create_tmp_files(lp.name, "mps", "sol")
        tmp_mps = os.path.abspath(tmp_mps)
        tmp_sol = os.path.abspath(tmp_sol)
        had_no_obj = lp.objective is None
        if had_no_obj:
            lp.objective = LpAffineExpression()
        try:
            variable_names = lp.writeMPS(tmp_mps, rename=1, with_objsense=True)[1]
            cmd = [self.path, tmp_mps, "--output", tmp_sol, "--format", "kv"]
            if self.timeLimit is not None:
                cmd += ["--time-limit", str(self.timeLimit)]
            if self.optionsDict.get("gapRel") is not None:
                cmd += ["--mip-gap", str(self.optionsDict["gapRel"])]
            if self.optionsDict.get("threads") is not None:
                cmd += ["--threads", str(self.optionsDict["threads"])]
            if not self.mip:
                cmd += ["--relax"]
            if self.method == "barrier":
                cmd += ["--barrier"]
            elif self.method == "pdlp":
                cmd += ["--pdlp"]
            if self.exact:
                cmd += ["--exact"]
            cmd += list(self.options)
            # the progress table goes to stderr; the result lines to stdout
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=None if self.msg else subprocess.PIPE, text=True)
            if proc.returncode != 0:
                err = (proc.stderr or "").strip() or proc.stdout.strip()
                raise PulpSolverError("feasible failed: " + err)
            result = dict(line.split(": ", 1) for line in proc.stdout.splitlines() if ": " in line)
            status, sol_status = {
                "optimal": (constants.LpStatusOptimal, constants.LpSolutionOptimal),
                "infeasible": (constants.LpStatusInfeasible, constants.LpSolutionInfeasible),
                "unbounded": (constants.LpStatusUnbounded, constants.LpSolutionUnbounded),
            }.get(result.get("status"), (constants.LpStatusNotSolved, constants.LpSolutionNoSolutionFound))
            values = {}
            if os.path.exists(tmp_sol):
                by_mps_name = {}
                with open(tmp_sol) as f:
                    for line in f:
                        if line.startswith("#") or not line.strip():
                            continue
                        name, value = line.split()
                        by_mps_name[name] = float(value)
                values = {name: by_mps_name[mps] for name, mps in variable_names.items() if mps in by_mps_name}
                for v in lp.variables():
                    if v.name not in values:
                        val = 0.0
                        if v.lowBound is not None and val < v.lowBound:
                            val = float(v.lowBound)
                        if v.upBound is not None and val > v.upBound:
                            val = float(v.upBound)
                        values[v.name] = val
                if status == constants.LpStatusNotSolved and values and self.mip and lp.isMIP():
                    # stopped by a limit with a feasible MIP solution
                    sol_status = constants.LpSolutionIntegerFeasible
            lp.assignVarsVals(values)
            lp.assignStatus(status, sol_status)
            return status
        finally:
            if had_no_obj:
                lp.objective = None
            self.delete_tmp_files(tmp_mps, tmp_sol)
