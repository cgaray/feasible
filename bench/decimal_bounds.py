"""Check integer bounds against Python fractions. Run with the CLI path as argument."""
import json
import math
import random
import subprocess
import sys
from collections import Counter
from fractions import Fraction


def cases():
    rng = random.Random(504)
    for _ in range(100):
        k = rng.randint(-2, 2)
        e = rng.choice([16, 17, 19, 30, 60, 320, 400])
        v = f"{k * 10**e + rng.choice([-1, 1]) * rng.randrange(1, 10)}e-{e}"
        for sense, op, reverse, kind, rounding in [
            ("Maximize", "<=", ">=", "L", math.floor),
            ("Minimize", ">=", "<=", "G", math.ceil),
        ]:
            def lp(row, bounds="-5 <= x <= 5", *, sense=sense):
                return (f"{sense}\n obj: x\nSubject To\n c: {row}\nBounds\n"
                        f" {bounds}\nGenerals\n x\nEnd\n")

            def mps(rhs, bounds=(-5, 5), ranges="", *, sense=sense, kind=kind):
                return (f"NAME TEST\nOBJSENSE\n {sense[:3].upper()}\nROWS\n N OBJ\n {kind} C\n"
                        f"COLUMNS\n X OBJ 1 C 1\nRHS\n B C {rhs}\n{ranges}BOUNDS\n"
                        f" LI BND X {bounds[0]}\n UI BND X {bounds[1]}\nENDATA\n")

            optimum = rounding(Fraction(v))
            lo, hi = (v, "5") if op == ">=" else ("-5", v)
            yield "row", lp(f"x {op} {v}"), optimum
            yield "reversed row", lp(f"{v} {reverse} x"), optimum
            yield "shift", lp(f"x + 1 {op} {v}"), optimum - 1
            yield "column", lp("x <= 5", f"{lo} <= x <= {hi}"), optimum
            yield "reversed column", lp("x <= 5", f"{hi} >= x >= {lo}"), optimum
            yield "chain", lp(f"{lo} <= x <= {hi}"), optimum
            yield "MPS range", mps(v, ranges="RANGES\n R C 2\n"), optimum
            yield "MPS row", mps(v), optimum
            yield "MPS column", mps(5 if kind == "L" else -5, (lo, hi)), optimum


if __name__ == "__main__":
    failures = Counter()
    for count, (name, text, expected) in enumerate(cases(), 1):
        run = subprocess.run([sys.argv[1], "-", "--format", "json"],
                             input=text, text=True, capture_output=True, timeout=10)
        result = json.loads(run.stdout or "{}")
        if run.returncode or result.get("status") != "optimal" or result.get("objective") != expected:
            if not failures[name]:
                print(name, text, expected, run.stdout, run.stderr)
            failures[name] += 1
    print(f"{sum(failures.values())} failures in {count} solves", dict(failures))
    sys.exit(bool(failures))
