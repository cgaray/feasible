#!/usr/bin/env python3
"""Benchmark harness: run LP/MIP instances on our solver, GLPK and HiGHS.

Usage (from the repo root; Python 3 stdlib only):
    python3 -I bench/run.py [--solvers ours,glpk,highs,highs-simplex]
                            [--set lp|lp-large|lp-infeasible|mip|all] [--filter REGEX]
                            [--time-limit 60] [--jobs 1]

Instances come from bench/instances.csv (written by bench/fetch.py).
Results go to bench/results/<timestamp>.csv (+ solver logs in
bench/results/<timestamp>-logs/), and a markdown summary is printed to stdout.

Solvers
  ours           target/release/feasible FILE --time-limit S --quiet --format json --check
                 (skipped with a notice if the binary does not exist)
  glpk           glpsol --freemps FILE --tmlim S [--mipgap G] -w SOLFILE
  highs          highs --model_file FILE --time_limit S --threads N
                 (+ options file with mip_rel_gap for MIPs)
  highs-simplex  as highs, plus --solver simplex (LP instances only)

Timing: the primary metric is the wall-clock time of the whole solver process
(reading + solving), identical for every solver.  The solver's self-reported
time is recorded as solver_time where available.  Every process is also
hard-killed at time_limit + grace.

Correctness: an "optimal" objective is compared with the known optimum
(|obj - ref| <= rtol * max(1, |ref|), default rtol 1e-6; i.e. relative 1e-6,
absolute 1e-6 near zero).  Claiming infeasible/unbounded on an instance with a
known optimum is also WRONG.  On an instance known to be infeasible (known_opt
"infeasible"), only a definite infeasible answer counts as solved,
and optimal or unbounded is WRONG. Feasible solutions must also satisfy the
original rows, bounds and (for MIPs) integrality within 1e-6 absolute.
Dual residuals are recorded when available. Replaying older Feasible CSVs
without primal diagnostics requires a fresh run to establish feasibility.

Aggregates: shifted geometric mean (SGM) of wall time, shift 1 s for LP and
10 s for MIP; unsolved or wrong runs count as time_limit.  "x vs REF" is the
shifted geometric mean of per-instance ratios (t+s)/(t_ref+s) over the
instances in the set (>1 means slower than REF).

Sets: lp = Netlib LP (group "netlib"); lp-large = Kennington LPs + LP
relaxations of larger MIPLIB 2017 instances (groups "kennington",
"miplib-relax"); lp-infeasible = Netlib's infeasible LPs (group
"netlib-infeas"); mip = the MIPLIB subset we tune on; mip-holdout = 30
MIPLIB 2017 benchmark instances never used for tuning (group
"miplib-holdout", see fetch.py); all = everything.  Each set gets its
own tables and aggregates.
"""

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

BENCH = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BENCH)
INSTANCES_CSV = os.path.join(BENCH, "instances.csv")
RESULTS = os.path.join(BENCH, "results")

RESIDUALS = ("row_viol", "bound_viol", "int_viol", "dual_viol")
PRIMAL_TOL = 1e-6

ALL_SOLVERS = ["ours", "glpk", "highs", "highs-simplex"]
SETS = ["lp", "lp-large", "lp-infeasible", "qp", "qp-large", "mip", "mip-holdout"]


def inst_set(inst):
    """Benchmark set of an instances.csv row (see --set)."""
    if inst["type"] == "mip":
        return "mip-holdout" if inst.get("group") == "miplib-holdout" else "mip"
    if inst["type"] == "qp":
        return "qp-large" if inst.get("group") == "maros-meszaros-large" else "qp"
    if inst.get("group") == "netlib-infeas":
        return "lp-infeasible"
    return "lp" if inst.get("group", "netlib") in ("", "netlib") else "lp-large"
STATUSES = ["optimal", "infeasible", "unbounded", "inf_or_unb", "time_limit",
            "iteration_limit", "error", "killed", "skipped"]


# --------------------------------------------------------------------------
# helpers

def known_of(inst):
    """The known optimum of an instances.csv row, "infeasible", or None."""
    k = inst.get("known_opt")
    return "infeasible" if k == "infeasible" else fnum(k)


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def run_proc(cmd, timeout, log_path):
    """Run cmd; returns (exit_code or None if killed, stdout+stderr text, wall seconds)."""
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    killed = False
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        killed = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, _ = p.communicate()
    except BaseException:  # interrupted: never leave solver processes behind
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        raise
    wall = time.perf_counter() - t0
    text = out.decode("utf-8", "replace")
    if log_path:
        with open(log_path, "w") as f:
            f.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
            f.write(text)
            f.write(f"\n[harness] exit={'KILLED' if killed else p.returncode} wall={wall:.3f}s\n")
    return (None if killed else p.returncode), text, wall


# --------------------------------------------------------------------------
# solver adapters: each returns dict(status, objective, solver_time, parse_time, note)

def run_ours(inst, path, args, log_path):
    cmd = [args.ours_bin, path, "--time-limit", str(args.time_limit)] + shlex.split(args.ours_args)
    if inst.get("seed"):
        cmd += ["--seed", str(0x9E3779B97F4A7C15 ^ int(inst["seed"]))]
    cmd.extend(["--quiet", "--format", "json", "--check"])
    rc, out, wall = run_proc(cmd, args.time_limit + args.grace, log_path)
    r = dict(status="error", objective=None, solver_time=None, parse_time=None,
             exit_code=rc, wall=wall, note="", cmd=cmd)
    if rc is None:
        r["status"] = "killed"
        return r
    if rc != 0:
        r["note"] = f"exit code {rc}"
        return r
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        r["note"] = "invalid solver JSON"
        return r
    if not isinstance(data, dict) or data.get("status") not in STATUSES:
        r["note"] = "missing or unrecognised solver status"
        return r
    objective = data.get("objective")
    if objective is not None and type(objective) not in (int, float):
        r["note"] = "invalid solver objective"
        return r
    r.update(status=data["status"], objective=objective,
             solver_time=data.get("time"), parse_time=data.get("parse_time"))
    diagnostics = data.get("check")
    if isinstance(diagnostics, dict):
        for key in RESIDUALS:
            value = diagnostics.get(key)
            if type(value) in (int, float):
                r[key] = value
    return r


GLPK_MSGS = [  # checked in order; limits first (glpsol may print an LP
               # "OPTIMAL ..." line for the MIP root before hitting a limit)
    ("TIME LIMIT EXCEEDED", "time_limit"),
    ("ITERATION LIMIT EXCEEDED", "iteration_limit"),
    ("INTEGER OPTIMAL SOLUTION FOUND", "optimal"),
    ("RELATIVE MIP GAP TOLERANCE REACHED", "optimal"),
    ("OPTIMAL LP SOLUTION FOUND", "optimal"),
    ("PROBLEM HAS NO INTEGER FEASIBLE SOLUTION", "infeasible"),
    ("HAS NO PRIMAL FEASIBLE SOLUTION", "infeasible"),
    ("PROBLEM HAS NO FEASIBLE SOLUTION", "infeasible"),
    ("PROBLEM HAS UNBOUNDED SOLUTION", "unbounded"),
    ("PROBLEM HAS NO DUAL FEASIBLE SOLUTION", "unbounded"),
]


def run_glpk(inst, path, args, tmp, log_path):
    solf = os.path.join(tmp, f"glpk-{inst['name']}.sol")
    fmt = "--mps" if args.glpk_fixed_mps or inst["group"] == "netlib-infeas" else "--freemps"
    tl = max(1, int(math.ceil(args.time_limit)))
    cmd = [args.glpk_bin, fmt, path, "--tmlim", str(tl), "-w", solf]
    if inst["type"] == "mip" and args.mip_gap is not None:
        cmd += ["--mipgap", repr(args.mip_gap)]
    cmd += shlex.split(args.glpk_args)
    rc, out, wall = run_proc(cmd, args.time_limit + args.grace, log_path)
    r = dict(status="error", objective=None, solver_time=None, parse_time=None,
             exit_code=rc, wall=wall, note="", cmd=cmd)
    if rc is None:
        r["status"] = "killed"
        return r
    status = None
    for msg, st in GLPK_MSGS:
        if inst["type"] == "mip" and msg == "OPTIMAL LP SOLUTION FOUND":
            continue  # that is the root relaxation, not the MIP
        if msg in out:
            status = st
            break
    m = re.search(r"Time used:\s*([0-9.]+)\s*secs", out)
    if m:
        r["solver_time"] = fnum(m.group(1))
    obj = None
    try:
        with open(solf) as f:
            for line in f:
                p = line.split()
                if p and p[0] == "s":
                    if p[1] == "bas" and len(p) >= 7:   # s bas m n pst dst obj
                        obj = fnum(p[6])
                        if status is None and p[4] == "f" and p[5] == "f":
                            status = "optimal"
                    elif p[1] == "mip" and len(p) >= 6:  # s mip m n sst obj
                        obj = fnum(p[5])
                        if p[4] == "o" and status is None:
                            status = "optimal"
                        elif p[4] == "n" and status is None:
                            status = "infeasible"
                    break
    except OSError:
        pass
    r["objective"] = obj
    if status is None:
        r["note"] = f"could not determine status (exit {rc}): " + " ".join(out.splitlines()[-2:])
        status = "error"
    elif rc != 0 and status == "optimal":
        r["note"] = f"exit code {rc}"
        status = "error"
    r["status"] = status
    return r


HIGHS_STATUS = {
    "optimal": "optimal",
    "infeasible": "infeasible",
    "unbounded": "unbounded",
    "primal infeasible or unbounded": "inf_or_unb",
    "time limit reached": "time_limit",
    "iteration limit reached": "iteration_limit",
}


def run_highs(inst, path, args, tmp, log_path, simplex=False):
    tag = "highs-simplex" if simplex else "highs"
    solf = os.path.join(tmp, f"{tag}-{inst['name']}.sol")
    optf = os.path.join(tmp, f"{tag}-{inst['name']}.opt")
    cmd = [args.highs_bin, "--model_file", path, "--time_limit", repr(float(args.time_limit)),
           "--solution_file", solf]
    if args.highs_threads is not None:
        cmd += ["--threads", str(args.highs_threads)]
    if inst.get("seed"):
        cmd += ["--random_seed", str(inst["seed"])]
    if simplex:
        cmd += ["--solver", "simplex"]
    if inst["type"] == "mip" and args.mip_gap is not None:
        with open(optf, "w") as f:
            f.write(f"mip_rel_gap = {args.mip_gap!r}\n")
        cmd += ["--options_file", optf]
    cmd += shlex.split(args.highs_args)
    rc, out, wall = run_proc(cmd, args.time_limit + args.grace, log_path)
    r = dict(status="error", objective=None, solver_time=None, parse_time=None,
             exit_code=rc, wall=wall, note="", cmd=cmd)
    if rc is None:
        r["status"] = "killed"
        return r
    raw_status = None
    obj = None
    try:
        with open(solf) as f:
            lines = f.read().splitlines()
        for i, line in enumerate(lines):
            if line.strip() == "Model status" and i + 1 < len(lines):
                raw_status = lines[i + 1].strip()
            m = re.match(r"^Objective\s+(\S+)", line)
            if m and obj is None:
                obj = fnum(m.group(1))
    except OSError:
        pass
    if raw_status is None:
        m = re.search(r"Model status\s*:\s*(.+)", out) or \
            re.search(r"^\s*Status\s{2,}(.+)$", out, re.M)
        if m:
            raw_status = m.group(1).strip()
    if obj is None:
        m = re.search(r"Objective value\s*:\s*(\S+)", out)
        if m:
            obj = fnum(m.group(1))
    m = re.search(r"HiGHS run time\s*:\s*([0-9.]+)", out) or \
        re.search(r"^\s*Timing\s+([0-9.]+)", out, re.M)
    if m:
        r["solver_time"] = fnum(m.group(1))
    status = HIGHS_STATUS.get((raw_status or "").lower())
    if status is None:
        status = "error"
        r["note"] = f"HiGHS model status {raw_status!r} (exit {rc})"
    r["status"] = status
    r["objective"] = obj
    return r


# --------------------------------------------------------------------------

def check_result(r, known, rtol, obj_rhs=0.0):
    """Returns (check, rel_err).

    known is the known optimum, or the string "infeasible" for an instance known
    to have no feasible point.

    known is in the standard MPS convention (objective constant = -RHS of the
    objective row). Pass obj_rhs only for glpsol, which adds it instead.
    """
    if known == "infeasible":
        if r["status"] == "infeasible":
            return "ok", None
        return ("WRONG" if r["status"] in ("optimal", "unbounded") else "-"), None
    if r["status"] == "optimal" and (r["objective"] is None or not math.isfinite(r["objective"])):
        return "WRONG", None
    if known is None:
        return ("unknown" if r["status"] == "optimal" else "-"), None
    if r["status"] == "optimal":
        err = abs(r["objective"] - known) / max(1.0, abs(known))
        if err > rtol and obj_rhs:
            alt = known + 2 * obj_rhs
            e2 = abs(r["objective"] - alt) / max(1.0, abs(alt))
            if e2 <= rtol:
                return "ok-conv", e2
        return ("ok" if err <= rtol else "WRONG"), err
    if r["status"] in ("infeasible", "unbounded", "inf_or_unb"):
        return "WRONG", None
    return "-", None


def score(inst, solver, result, rtol):
    known = known_of(inst)
    # Only glpsol uses the opposite sign for the objective constant.
    rhs = fnum(inst.get("obj_rhs")) if solver == "glpk" else None
    check, error = check_result(result, known, rtol, rhs)
    if solver == "ours" and (result["status"] == "optimal" or result["objective"] is not None):
        required = ["row_viol", "bound_viol"]
        if inst["type"] == "mip":
            required.append("int_viol")
        for key in required:
            value = result.get(key)
            if value is None or not 0 <= value <= PRIMAL_TOL:
                check = "WRONG"
                result["violation"] = f"{key}={value!r} (required 0..{PRIMAL_TOL:g})"
                break
    result.update(known=known, check=check, rel_err=error)
    return dict(known_opt=inst.get("known_opt", ""), check=check,
                rel_err="" if error is None else f"{error:.3e}")


def sgm(values, shift):
    if not values:
        return float("nan")
    return math.exp(sum(math.log(v + shift) for v in values) / len(values)) - shift


def solver_version(args, s):
    try:
        if s == "glpk":
            out = subprocess.run([args.glpk_bin, "--version"], capture_output=True, text=True).stdout
            return out.splitlines()[0].strip()
        if s.startswith("highs"):
            out = subprocess.run([args.highs_bin, "--version"], capture_output=True, text=True).stdout
            return out.splitlines()[0].strip()
        if s == "ours":
            st = os.stat(args.ours_bin)
            return f"{os.path.relpath(args.ours_bin, ROOT)} (built {dt.datetime.fromtimestamp(st.st_mtime):%Y-%m-%d %H:%M})"
    except (OSError, IndexError, ValueError, OverflowError):
        return "?"
    return "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solvers", default="ours,glpk,highs,highs-simplex",
                    help=f"comma list from {','.join(ALL_SOLVERS)} (default: all)")
    ap.add_argument("--set", choices=SETS + ["all"], default="all")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 on any WRONG result, error or crash (for CI)")
    ap.add_argument("--require-solved", action="store_true",
                    help="like --strict, and also exit 1 if ours does not solve every "
                         "instance with a checked result")
    ap.add_argument("--filter", default=None, help="regex on instance name (re.search)")
    ap.add_argument("--time-limit", type=float, default=60.0, help="seconds per run (default 60)")
    ap.add_argument("--grace", type=float, default=None,
                    help="extra seconds before a run is hard-killed (default max(5, 0.25*limit))")
    ap.add_argument("--jobs", type=int, default=1, help="parallel runs (default 1 for timing fidelity)")
    ap.add_argument("--seeds", type=int, default=1,
                    help="repeat each instance with different seeds for ours and HiGHS "
                         "(as NAME#k; seed 0 is each solver's default) to measure performance "
                         "variability; the summary covers all runs")
    ap.add_argument("--rtol", type=float, default=1e-6, help="objective tolerance (default 1e-6)")
    ap.add_argument("--mip-gap", type=float, default=1e-6,
                    help="relative MIP gap passed to GLPK/HiGHS (default 1e-6; <0 = solver default)")
    ap.add_argument("--lp-shift", type=float, default=1.0)
    ap.add_argument("--mip-shift", type=float, default=10.0)
    ap.add_argument("--ours-bin", default=os.path.join(ROOT, "target", "release", "feasible"))
    ap.add_argument("--ours-args", default="",
                    help="extra arguments for our solver, e.g. '--threads 1'")
    ap.add_argument("--glpk-bin", default=shutil.which("glpsol") or "/opt/homebrew/bin/glpsol")
    ap.add_argument("--glpk-fixed-mps", action="store_true", help="use --mps instead of --freemps")
    ap.add_argument("--glpk-args", default="", help="extra glpsol arguments")
    ap.add_argument("--highs-bin", default=shutil.which("highs") or "/opt/homebrew/bin/highs")
    ap.add_argument("--highs-threads", type=int, default=1,
                    help="HiGHS --threads (default 1; 0 = HiGHS automatic)")
    ap.add_argument("--highs-args", default="", help="extra highs arguments")
    ap.add_argument("--out", default=None, help="results CSV path (default bench/results/<timestamp>.csv)")
    ap.add_argument("--no-logs", action="store_true", help="do not keep solver logs")
    ap.add_argument("--summarize", metavar="CSV", default=None,
                    help="do not run anything: re-check an existing results CSV against the "
                         "current instances.csv (rewriting its check/rel_err columns) and "
                         "print its summary (honours --set/--filter/--solvers)")
    args = ap.parse_args()

    def _term(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    if args.grace is None:
        args.grace = max(5.0, 0.25 * args.time_limit)
    if args.mip_gap is not None and args.mip_gap < 0:
        args.mip_gap = None
    if args.highs_threads == 0:
        args.highs_threads = None

    solvers = [s.strip() for s in args.solvers.split(",") if s.strip()]
    for s in solvers:
        if s not in ALL_SOLVERS:
            ap.error(f"unknown solver {s!r}")
    if len(set(solvers)) != len(solvers):
        ap.error("duplicate solver")
    if not math.isfinite(args.rtol) or args.rtol < 0:
        ap.error("--rtol must be finite and nonnegative")
    if args.seeds < 1:
        ap.error("--seeds must be positive")
    if args.require_solved and "ours" not in solvers:
        ap.error("--require-solved needs ours")
    if args.summarize:
        return summarize(args, solvers)
    notices = []
    if "ours" in solvers and not os.path.exists(args.ours_bin):
        notices.append(f"our solver binary not found at {os.path.relpath(args.ours_bin, ROOT)}; "
                       "skipping 'ours' (build with: cargo build --release --bin feasible)")
        solvers.remove("ours")
    for s, b in (("glpk", args.glpk_bin), ("highs", args.highs_bin), ("highs-simplex", args.highs_bin)):
        if s in solvers and not (b and os.path.exists(b)):
            notices.append(f"{s} binary not found; skipping")
            solvers.remove(s)

    if notices and (args.strict or args.require_solved):
        ap.error("; ".join(notices))
    insts = select_instances(args)
    if args.seeds > 1:
        # performance variability (Danna; cf. Maher, "How to compute"): the
        # same instance with other random seeds counts as further runs
        insts = [dict(i, name=f"{i['name']}#{k}", seed=k) for i in insts for k in range(args.seeds)]
    missing = [i["name"] for i in insts if not os.path.exists(os.path.join(BENCH, i["path"]))]
    if missing:
        notices.append(f"{len(missing)} instance file(s) missing (run bench/fetch.py): "
                       + ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else ""))
        if args.strict or args.require_solved:
            ap.error(notices[-1])
        insts = [i for i in insts if i["name"] not in missing]
    if not insts or not solvers:
        for n in notices:
            print(f"> NOTE: {n}")
        print("nothing to run")
        return 1

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    os.makedirs(RESULTS, exist_ok=True)
    out_csv = args.out or os.path.join(RESULTS, f"{stamp}.csv")
    log_dir = None if args.no_logs else os.path.splitext(out_csv)[0] + "-logs"
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="glpkrs-bench-")

    def run_one(inst, solver):
        path = os.path.join(BENCH, inst["path"])
        lp = os.path.join(log_dir, f"{inst['name']}.{solver}.log") if log_dir else None
        if solver == "ours":
            return run_ours(inst, path, args, lp)
        if solver == "glpk":
            return run_glpk(inst, path, args, tmp, lp)
        if solver == "highs":
            return run_highs(inst, path, args, tmp, lp)
        if solver == "highs-simplex":
            return run_highs(inst, path, args, tmp, lp, simplex=True)
        raise ValueError(solver)

    tasks = [(i, s) for i in insts for s in solvers
             if not (s == "highs-simplex" and i["type"] != "lp")
             and not (s == "glpk" and i["type"] == "qp")]
    if not tasks:
        ap.error("no compatible solver for the selected instances")
    print(f"[run.py] {len(insts)} instances, {len(tasks)} runs, "
          f"time limit {args.time_limit:g}s, jobs {args.jobs}", file=sys.stderr, flush=True)

    fields = ["timestamp", "instance", "type", "solver", "status", "objective", "known_opt",
              "check", "rel_err", "wall_time", "solver_time", "parse_time", "exit_code",
              "time_limit", "note", "command", *RESIDUALS]
    results = {}
    lock = threading.Lock()
    fcsv = open(out_csv, "w", newline="")
    wcsv = csv.DictWriter(fcsv, fieldnames=fields, lineterminator="\n")
    wcsv.writeheader()
    done = [0]

    def task(i, s):
        try:
            r = run_one(i, s)
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            r = dict(status="error", objective=None, solver_time=None, parse_time=None,
                     exit_code=None, wall=0.0, note=f"harness error: {e}", cmd=[])
        row = dict(timestamp=stamp, instance=i["name"], type=i["type"], solver=s,
                   status=r["status"],
                   objective="" if r["objective"] is None else repr(r["objective"]),
                   wall_time=f"{r['wall']:.4f}",
                   solver_time="" if r["solver_time"] is None else r["solver_time"],
                   parse_time="" if r["parse_time"] is None else r["parse_time"],
                   exit_code="" if r["exit_code"] is None else r["exit_code"],
                   time_limit=args.time_limit, note=r["note"],
                   command=" ".join(shlex.quote(c) for c in r["cmd"]))
        row.update({key: r.get(key) for key in RESIDUALS})
        row.update(score(i, s, r, args.rtol))
        with lock:
            results[(i["name"], s)] = r
            wcsv.writerow(row)
            fcsv.flush()
            done[0] += 1
            flag = "  <-- WRONG" if r["check"] == "WRONG" else ""
            print(f"[{done[0]}/{len(tasks)}] {i['name']:<22} {s:<14} {r['status']:<15} "
                  f"{r['wall']:8.2f}s  obj={row['objective'] or '-'}{flag}",
                  file=sys.stderr, flush=True)

    try:
        if args.jobs <= 1:
            for i, s in tasks:
                task(i, s)
        else:
            with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
                list(ex.map(lambda t: task(*t), tasks))
    finally:
        fcsv.close()
        shutil.rmtree(tmp, ignore_errors=True)

    return report(insts, solvers, results, args, out_csv, notices)


def report(insts, solvers, results, args, out_csv, notices):
    print_summary(insts, solvers, results, args, out_csv, notices)
    if args.require_solved and any((i["name"], "ours") not in results for i in insts):
        print("missing results for ours", file=sys.stderr)
        return 1
    if args.strict or args.require_solved:
        bad = sorted(f"{n} ({s}: {r['status']}, {r['check']})" for (n, s), r in results.items()
                     if r["check"] == "WRONG" or r["status"] in ("error", "killed")
                     or (args.require_solved and s == "ours" and not solved_ok(r)))
        if bad:
            print("strict: failed: " + ", ".join(bad), file=sys.stderr)
            return 1
    return 0


def select_instances(args):
    with open(INSTANCES_CSV, newline="") as f:
        insts = list(csv.DictReader(f))
    if args.set != "all":
        insts = [i for i in insts if inst_set(i) == args.set]
    if args.filter:
        rx = re.compile(args.filter)
        insts = [i for i in insts if rx.search(i["name"])]
    return insts


def summarize(args, solvers):
    path = args.summarize
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames
        rows = list(rd)
    by_name = {i["name"]: i for i in select_instances(args)}
    results = {}
    selected = {}
    for row in rows:
        name, solver = row["instance"], row["solver"]
        i = by_name.get(re.sub(r"#\d+$", "", name))
        if i is None or solver not in solvers:
            continue
        if (name, solver) in results:
            print(f"duplicate run: {name} ({solver})", file=sys.stderr)
            return 1
        selected[name] = dict(i, name=name)
        r = dict(status=row["status"], objective=fnum(row["objective"]), wall=float(row["wall_time"]),
                 note=row["note"], exit_code=row["exit_code"])
        r.update({key: fnum(row.get(key)) for key in RESIDUALS})
        row.update(score(i, solver, r, args.rtol))
        results[name, solver] = r
        if args.time_limit == 60.0 and row.get("time_limit"):
            args.time_limit = float(row["time_limit"])
    if not results:
        print("no matching runs", file=sys.stderr)
        return 1
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    present = {solver for _, solver in results}
    return report(list(selected.values()), [s for s in solvers if s in present],
                  results, args, path, [])


# --------------------------------------------------------------------------
# markdown summary

def cell(r):
    if r is None:
        return ""
    st, chk = r["status"], r["check"]
    if chk == "WRONG":
        return f"**WRONG** {r['wall']:.2f}" if st == "optimal" else f"**WRONG({st})**"
    if st == "optimal" or solved_ok(r):
        return f"{r['wall']:.2f}" + {"unknown": "?", "ok-conv": "c"}.get(chk, "")
    short = {"time_limit": "TL", "killed": "KILLED", "iteration_limit": "ITL", "error": "ERR",
             "infeasible": "INF", "unbounded": "UNB", "inf_or_unb": "INF/UNB"}
    return short.get(st, st)


def solved_ok(r):
    return r is not None and r["check"] in ("ok", "ok-conv")


def effective_times(instances, results, solver, limit):
    times = []
    for inst in instances:
        result = results.get((inst["name"], solver))
        times.append(min(result["wall"], limit) if solved_ok(result) else limit)
    return times


def print_summary(insts, solvers, results, args, out_csv, notices):
    tl = args.time_limit
    P = print
    P(f"# Benchmark results {dt.datetime.now():%Y-%m-%d %H:%M}\n")
    P(f"- results CSV: `{os.path.relpath(out_csv, ROOT)}`")
    P(f"- time limit {tl:g}s; wall time in seconds; objective tolerance {args.rtol:g}")
    P(f"- Feasible absolute primal tolerance {PRIMAL_TOL:g} (rows, bounds, integrality)")
    if not args.summarize:
        P(f"- host: {platform.platform()} ({platform.machine()}), jobs={args.jobs}, "
          f"MIP gap={args.mip_gap if args.mip_gap is not None else 'solver default'}")
        for s in solvers:
            extra = ""
            if s == "ours":
                extra = f"; extra args: `{args.ours_args}`" if args.ours_args else "; default options"
            elif s.startswith("highs"):
                extra = f"; --threads {args.highs_threads if args.highs_threads is not None else '0 (auto)'}"
            P(f"- {s}: {solver_version(args, s)}{extra}")
    for n in notices:
        P(f"- NOTE: {n}")
    P("")
    P("Cells: wall seconds; `?` = no known optimum (unverified, excluded from solved); "
      "`c` = matches the known optimum only under a different objective-constant "
      "convention (objective-row RHS); TL = time limit; "
      "ERR = error; **WRONG** = status, objective or primal check failed.\n")

    for typ in SETS:
        tin = [i for i in insts if inst_set(i) == typ]
        if not tin:
            continue
        ss = [s for s in solvers if any((i["name"], s) in results for i in tin)]
        shift = args.mip_shift if typ.startswith("mip") else args.lp_shift
        P(f"## {typ.upper()} ({len(tin)} instances)\n")
        P("| instance | rows | cols | nnz | " + " | ".join(ss) + " |")
        P("|---|---:|---:|---:|" + "---:|" * len(ss))
        for i in tin:
            P(f"| {i['name']} | {i['rows']} | {i['cols']} | {i['nnz']} | "
              + " | ".join(cell(results.get((i['name'], s))) for s in ss) + " |")
        P("")

        refs = [x for x in ("highs", "glpk") if x in ss]
        P(f"### {typ.upper()} aggregate (SGM shift {shift:g}s; unsolved/wrong = {tl:g}s)\n")
        hdr = "| solver | solved | failed | wrong | SGM time (s) |" + \
            "".join(f" x vs {r} |" for r in refs)
        P(hdr)
        P("|---|---:|---:|---:|---:|" + "---:|" * len(refs))
        for s in ss:
            rs = [results.get((i["name"], s)) for i in tin]
            n_ok = sum(1 for r in rs if solved_ok(r))
            n_wrong = sum(1 for r in rs if r is not None and r["check"] == "WRONG")
            n_fail = len(rs) - n_ok - n_wrong
            ts = effective_times(tin, results, s, tl)
            cols = []
            for ref in refs:
                tr = effective_times(tin, results, ref, tl)
                g = math.exp(sum(math.log((a + shift) / (b + shift)) for a, b in zip(ts, tr)) / len(ts))
                cols.append(f"{g:.2f}")
            P(f"| {s} | {n_ok} | {n_fail} | {n_wrong} | {sgm(ts, shift):.3f} |" + "".join(f" {c} |" for c in cols))
        P("")
        wrong = [(i["name"], s, results[(i["name"], s)]) for i in tin for s in ss
                 if results.get((i["name"], s)) and results[(i["name"], s)]["check"] == "WRONG"]
        if wrong:
            P("### !!! WRONG RESULTS !!!\n")
            for n, s, r in wrong:
                detail = f", {r['violation']}" if "violation" in r else ""
                P(f"- **{n} / {s}**: status {r['status']}, objective {r['objective']!r}, "
                  f"known {r['known']!r}{detail}" + (f", rel err {r['rel_err']:.2e}" if r['rel_err'] is not None else ""))
            P("")
        errs = [(i["name"], s, results[(i["name"], s)]) for i in tin for s in ss
                if results.get((i["name"], s)) and results[(i["name"], s)]["note"]]
        if errs:
            P("### Notes\n")
            for n, s, r in errs:
                P(f"- {n} / {s}: {r['note']}")
            P("")


if __name__ == "__main__":
    sys.exit(main())
