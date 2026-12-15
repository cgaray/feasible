"""Verify LP presolve and reconstruction against a serial solve and known answers."""

import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import fetch, run

ROOT = Path(run.ROOT)

CASES = ("afiro", "singleton", "infeasible")
TOL = run.PRIMAL_TOL


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def fixture(name, seed, directory):
    if name == "afiro":
        # Decoded Netlib input, checked against bench/fetch.py in CI.
        path = directory / "input.mps"
        path.write_bytes((ROOT / "bench/fixtures/afiro.mps").read_bytes())
        return path, run.known_of(fetch.read_existing_instances()[name]), {}

    # x <= a and z >= c force y <= b. Meeting demand requires all three
    # bounds tight, or is impossible when demand is increased by one.
    rng = random.Random(seed)
    a, b, c = (rng.randint(1, 50) for _ in range(3))
    impossible = name == "infeasible"
    path = directory / "input.lp"
    path.write_text(f"""Minimize
 obj: x + 3 y + 2 z
Subject To
 redundant: x >= 0
 tight: x <= {a}
 demand: x + y >= {a + b + impossible}
 forcing: y + z <= {b + c}
 floor: z >= {c}
End
""")
    if impossible:
        return path, "infeasible", {}
    return path, a + 3 * b + 2 * c, dict(x=a, y=b, z=c)


def close(value, expected):
    return type(value) in (int, float) and math.isclose(value, expected, abs_tol=TOL, rel_tol=TOL)


def validate(data, expected, assignment):
    status = "infeasible" if expected == "infeasible" else "optimal"
    if not isinstance(data, dict) or data.get("status") != status:
        return [f"expected status {status}"]
    if status == "infeasible":
        return ["unexpected incumbent"] if "objective" in data or "solution" in data else []
    errors = []
    if not close(data.get("objective"), expected):
        errors.append(f"expected objective {expected}")
    checks = data.get("check")
    for key in ("row_viol", "bound_viol", "dual_viol"):
        value = checks.get(key) if isinstance(checks, dict) else None
        if type(value) not in (int, float) or not 0 <= value <= TOL:
            errors.append(f"{key}={value!r} outside [0, {TOL:g}]")
    solution = data.get("solution")
    if not isinstance(solution, dict) or not solution:
        errors.append("missing assignment")
    else:
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in solution.values()):
            errors.append("nonfinite or invalid assignment")
        for key, expected_value in assignment.items():
            if not close(solution.get(key), expected_value):
                errors.append(f"expected {key}={expected_value}")
    return errors


def verify(name, seed, binary, revision, build):
    directory = ROOT / "target/verification/presolve" / name
    directory.mkdir(parents=True, exist_ok=True)
    path, expected, assignment = fixture(name, seed, directory)
    common = [str(binary), path.name, "--threads", "1", "--no-concurrent", "--seed", str(seed),
              "--format", "json", "--check", "--print-solution", "--verbose"]
    commands = {"on": common, "off": [*common, "--no-presolve"]}
    write_json(directory / "manifest.json", dict(
        revision=revision, build=build, features="default", binary_sha256=fetch.sha256(binary),
        input=path.name, sha256=fetch.sha256(path), seed=seed, commands=commands,
        tolerance=TOL, expected=expected, assignment=assignment))
    errors = []
    rows = []
    objectives = []
    for mode, cmd in commands.items():
        prefix = directory / f"presolve-{mode}"
        try:
            with prefix.with_suffix(".log").open("w") as log, prefix.with_suffix(".json").open("w") as output:
                result = subprocess.run(cmd, cwd=directory, stdout=output, stderr=log, timeout=30)
            if result.returncode:
                errors.append(f"{mode}: exit {result.returncode}")
                continue
            trace = [line for line in prefix.with_suffix(".log").read_text().splitlines() if line.startswith("presolve:")]
            if bool(trace) != (mode == "on"):
                errors.append(f"{mode}: unexpected presolve trace {trace}")
            if mode == "on" and assignment and not any(" -> " in line for line in trace):
                errors.append("singleton fixture did not exercise a reduction")
            data = json.loads(prefix.with_suffix(".json").read_text())
        except (subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            errors.append(f"{mode}: {exc}")
            continue
        issues = validate(data, expected, assignment)
        errors.extend(f"{mode}: {issue}" for issue in issues)
        if not issues and expected != "infeasible":
            objectives.append(data["objective"])
        if isinstance(data, dict):
            checks = data.get("check")
            metrics = [data.get(k, "-") for k in ("status", "objective", "iterations")]
            metrics += [checks.get(k, "-") if isinstance(checks, dict) else "-"
                        for k in ("row_viol", "bound_viol", "dual_viol")]
            rows.append("| " + " | ".join(map(str, [mode, *metrics])) + " |")
    if len(objectives) == 2 and not close(*objectives):
        errors.append("objectives disagree")
    delta = abs(objectives[0] - objectives[1]) if len(objectives) == 2 else None
    write_json(directory / "comparison.json", dict(passed=not errors, objective_delta=delta, errors=errors))
    label = "FAIL" if errors else "PASS"
    summary = directory / "summary.md"
    summary.write_text("\n".join([
        f"# {name} — {label}", "", f"Seed {seed}, expected {expected}, tolerance {TOL:g}", "",
        "| Presolve | Status | Objective | Iterations | Row | Bound | Dual |",
        "|---|---|---:|---:|---:|---:|---:|", *rows, "", *[f"- {e}" for e in errors], ""]))
    print(label, summary)
    return not errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature", choices=["presolve"])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", choices=CASES)
    group.add_argument("--suite", choices=["smoke"], help="all three cases (default)")
    parser.add_argument("--seed", type=int, default=1842, help="fixture and simplex seed")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**64:
        parser.error("seed must be an unsigned 64-bit integer")
    build = ["cargo", "build", "--locked", "--release", "--bin", "feasible", "--target-dir", "target"]
    subprocess.run(build, cwd=ROOT, check=True)
    binary = ROOT / "target/release/feasible"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    cases = [args.case] if args.case else CASES
    results = [verify(name, args.seed, binary, revision, build) for name in cases]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
