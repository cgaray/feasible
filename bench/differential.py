"""Compare bounded integer LPs with enumeration, toggling presolve in each solver.

Build with cargo build --release --features exact. Requires SCIP exact on PATH.
Run python3 bench/differential.py OUTPUT_DIRECTORY. Each case is reproducible
from its ID alone. A disagreement saves the LP and all six solver transcripts.
"""
import argparse
import itertools
import json
import random
import re
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

FAMILIES = ("integer", "binary", "equality", "scaled", "boundary")
MODES = ("float", "exact", "scip")
NAMES = "abcdef"


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def decimal(x, places):
    if not places:
        return str(x)
    units, remainder = divmod(abs(x), 10**places)
    return f"{'-' if x < 0 else ''}{units}.{remainder:0{places}}"


def generate(index):
    rng = random.Random(20261214 + index)
    family = FAMILIES[index % len(FAMILIES)]
    n = rng.randint(4, 6) if family == "binary" else rng.randint(2, 4)
    bounds = [(0, 1) if family == "binary" else (rng.randint(-2, 0), rng.randint(1, 4)) for _ in range(n)]
    witness = tuple(rng.randint(lower, upper) for lower, upper in bounds)
    maximize = rng.choice([True, False])

    def vector():
        return tuple(rng.choice([-5, -3, -2, -1, 1, 2, 3, 5]) for _ in range(n))

    def expr(coeffs, places=0):
        return " ".join(("- " if a < 0 else "+ ") + decimal(abs(a), places) + " " + name
                        for a, name in zip(coeffs, NAMES))

    costs = vector()
    lines = ["Maximize" if maximize else "Minimize", " obj: " + expr(costs), "Subject To"]
    rows = []
    planted = rng.random() < 0.65
    for i in range(rng.randint(2, 6)):
        coeffs = vector()
        op = "=" if family == "equality" and i == 0 else rng.choice(["<=", ">="])
        sign = 1 if op == "<=" else -1
        rhs = dot(coeffs, witness) + (0 if op == "=" else sign*rng.randrange(5))
        if not planted:
            rhs += rng.randint(-5, 5)
        places = 0
        if family == "scaled":
            power = rng.choice([-6, -3, 0, 3, 6])
            places = max(0, -power)
            scale = 10**max(0, power)
            coeffs = tuple(a*scale for a in coeffs)
            rhs *= scale
        if family == "boundary":
            places = rng.choice([5, 7, 9, 14, 17])
            rhs = rhs*10**places + rng.choice([-1, 1])
            lines.append(f" r{i}: {expr(coeffs)} {op} {decimal(rhs, places)}")
            coeffs = tuple(a*10**places for a in coeffs)
        else:
            lines.append(f" r{i}: {expr(coeffs, places)} {op} {decimal(rhs, places)}")
        rows.append((coeffs, op, rhs, 10**places))
    lines += ["Bounds", *(f" {lower} <= {x} <= {upper}" for x, (lower, upper) in zip(NAMES, bounds)),
              "Generals", " " + " ".join(NAMES[:n]), "End"]

    def violation(point):
        worst = 0
        for a, op, rhs, scale in rows:
            delta = dot(a, point) - rhs
            error = abs(delta) if op == "=" else delta if op == "<=" else -delta
            worst = max(worst, error/(scale+abs(rhs)))
        return worst

    points = itertools.product(*(range(lower, upper+1) for lower, upper in bounds))
    values = [dot(costs, p) for p in points if violation(p) == 0]
    optimum = (max if maximize else min)(values, default=None)
    return "\n".join(lines)+"\n", bounds, costs, optimum, violation


def solve(solver, path, mode, off):
    if mode == "scip":
        cmd = ["scip", "-c", "set exact enable TRUE"]
        if off:
            cmd += ["-c", "set presolving maxrounds 0"]
        cmd += ["-c", f"read {path}", "-c", "optimize", "-c", "display solution", "-c", "quit"]
    else:
        cmd = [solver, path, "--format", "json", "--print-solution"]
        if mode == "exact":
            cmd.append("--exact")
        if off:
            cmd.append("--no-presolve")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return "timeout", {}, "timeout"
    log = proc.stdout + proc.stderr
    if proc.returncode:
        return "error", {}, log
    if mode == "scip":
        if re.search(r"^SCIP Status.*\[infeasible\]", log, re.M):
            return None, {}, log
        value = re.search(r"^Exact Primal Bound\s*:\s*(\S+)", log, re.M)
        if not value or "[optimal solution found]" not in log:
            return "unknown", {}, log
        point = dict(re.findall(r"^([a-f])\s+(\S+)\s+\(obj:", log, re.M))
        return value[1], point, log
    result = json.loads(proc.stdout)
    if result["status"] == "infeasible":
        return None, {}, log
    if result["status"] != "optimal":
        return "unknown", {}, log
    return result.get("objective_exact", result["objective"]), result.get("solution", {}), log


def run(index, args):
    text, bounds, costs, expected, violation = generate(index)
    result = {"id": index, "family": FAMILIES[index % len(FAMILIES)], "expected": expected}
    logs = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"test.lp"
        path.write_text(text)
        for mode in MODES:
            for off in [False, True]:
                key = mode + ("_off" if off else "_on")
                value, solution, logs[key] = solve(args.solver, path, mode, off)
                verdict = "ok"
                if value is None:
                    if expected is not None:
                        verdict = "false_infeasible"
                elif value in ("error", "timeout", "unknown"):
                    verdict = value
                else:
                    raw = [Fraction(str(solution.get(x, 0))) for x in NAMES[:len(bounds)]]
                    p = tuple(map(round, raw))
                    score = dot(p, costs)
                    error = violation(p)
                    if any(abs(x-y) > (1e-6 if mode == "float" else 0) or not lower <= y <= upper
                           for x, y, (lower, upper) in zip(raw, p, bounds)):
                        verdict = "invalid_variable"
                    elif abs(Fraction(str(value))-score) > (1e-6 if mode == "float" else 0):
                        verdict = "wrong_objective"
                    elif error:
                        verdict = "near_boundary" if error <= 1e-7 else "invalid_row"
                    elif score != expected:
                        verdict = "suboptimal"
                result[key] = [verdict, value]
    if any(result[k][0] != "ok" for k in logs):
        (args.out/f"{index}.lp").write_text(text)
        (args.out/f"{index}.json").write_text(json.dumps(logs))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--solver", default="target/release/feasible")
    parser.add_argument("--cases", type=int, default=10000)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    with (args.out/"results.jsonl").open("w", buffering=1) as stream, ThreadPoolExecutor(args.jobs) as pool:
        for row in pool.map(lambda i: run(i, args), range(args.start, args.start+args.cases)):
            print(json.dumps(row), file=stream)
            counts.update((k,v[0]) for k,v in row.items() if isinstance(v,list))
    for key, count in sorted(counts.items()):
        print(*key, count)
    if any(verdict != "ok" for _, verdict in counts):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
