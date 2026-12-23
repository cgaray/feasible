#!/usr/bin/env python3
"""Compare the Blood solver with the Rust one, on MPS files or on small random models.

    python3 -I blood/compare.py BLOOD_BIN RUST_BIN FILE...       # model files
    python3 -I blood/compare.py BLOOD_BIN RUST_BIN --random N    # N random models

Prints every disagreement and exits 1 if there is one. `unproven` and a reached limit claim
nothing, and neither does a file both refuse, so they are counted apart as `open`. Python 3 stdlib only.
"""

import argparse
import concurrent.futures
import math
import os
import random
import subprocess
import sys
import tempfile

CLAIMS = ("optimal", "infeasible", "unbounded")


def solve(cmd, limit):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=limit + 30)
    except subprocess.TimeoutExpired:
        return {"status": "hang"}
    res = dict(line.split(": ", 1) for line in out.stdout.splitlines() if ": " in line)
    res.setdefault("status", "crash: " + out.stderr[-300:])
    return res


def model(seed):
    """A small MPS model; the data is integral, and many are infeasible or unbounded."""
    r = random.Random(seed)
    m, n = r.randint(1, 7), r.randint(1, 7)
    share = r.choice((0.0, 0.0, 0.5, 1.0))
    rows = [r.choice("LLGGE") for _ in range(m)]
    out = ["NAME r", "OBJSENSE", "    " + r.choice(("MIN", "MAX")), "ROWS", " N obj"]
    out += [f" {k} r{i}" for i, k in enumerate(rows)] + ["COLUMNS"]
    bounds = []
    for j in range(n):
        integer = r.random() < share
        if integer:
            out.append(" M 'MARKER' 'INTORG'")
        out.append(f" x{j} obj {r.randint(-5, 5)}")
        out += [f" x{j} r{i} {r.choice((-1, 1)) * r.randint(1, 9)}" for i in range(m) if r.random() < 0.6]
        if integer:
            out.append(" M 'MARKER' 'INTEND'")
        lo, hi = r.randint(-6, 3), r.randint(4, 12)
        kind = r.choice(("box", "box", "low", "free", "up")) if not integer else "box"
        if kind == "free":
            bounds.append(f" FR b x{j}")
        if kind == "up":
            bounds.append(f" MI b x{j}")
        if kind in ("box", "low"):
            bounds.append(f" LO b x{j} {lo}")
        if kind in ("box", "up"):
            bounds.append(f" UP b x{j} {hi}")
    out += ["RHS"] + [f" rhs r{i} {r.randint(-20, 25)}" for i in range(m)]
    ranged = [i for i in range(m) if r.random() < 0.2]
    out += ["RANGES"] + [f" rng r{i} {r.randint(-9, 9)}" for i in ranged] if ranged else []
    return "\n".join(out + ["BOUNDS"] + bounds + ["ENDATA", ""])


def verdict(a, b):
    if a["status"] not in CLAIMS or b["status"] not in CLAIMS:
        if "error" in (a["status"], b["status"]):
            return "open" if a["status"] == b["status"] else "BAD"
        return "open" if a["status"] in (*CLAIMS, "unproven", "time_limit", "node_limit") else "BAD"
    if a["status"] != b["status"]:
        return "BAD"
    if a["status"] == "optimal":
        x, y = float(a["objective"]), float(b["objective"])
        if not math.isclose(x, y, rel_tol=2e-6, abs_tol=1e-6):
            return "BAD"
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("blood")
    ap.add_argument("rust")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--random", type=int, default=0, metavar="N")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=1, help="threads for the Blood solver")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    def one(path):
        limit = str(args.time_limit)
        a = solve([args.blood, path, "-t", limit, "-j", str(args.threads)], args.time_limit)
        b = solve([args.rust, path, "-t", limit, "-f", "kv", "-j", "1"], args.time_limit)
        return path, a, b, verdict(a, b)

    count, claims = {"ok": 0, "open": 0, "BAD": 0}, {}
    with tempfile.TemporaryDirectory() as tmp:
        files = list(args.files)
        for k in range(args.seed, args.seed + args.random):
            files.append(os.path.join(tmp, f"{k}.mps"))
            with open(files[-1], "w", encoding="utf-8") as f:
                f.write(model(k))
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            for path, a, b, v in pool.map(one, files):
                count[v] += 1
                claims[b["status"]] = claims.get(b["status"], 0) + 1
                if v != "ok":
                    name = os.path.basename(path)
                    print(f"{v:4} {name}: blood {a['status']} {a.get('objective', '')}, rust {b['status']} {b.get('objective', '')}")
    print(f"{count['ok']} agree, {count['open']} open, {count['BAD']} disagree; Rust said {claims}")
    return 1 if count["BAD"] else 0


if __name__ == "__main__":
    sys.exit(main())
