# Verifiable results

A solver's answer is only as trustworthy as its code. feasible can back its answers with evidence that does not depend on that code:

- for an **infeasible** model, an *irreducible infeasible subsystem* (IIS): the few constraints and bounds that conflict (see [Reading results](results.md#why-is-my-model-infeasible));
- for an **optimal or infeasible MIP**, a *certificate* in the [VIPR format](https://github.com/ambros-gleixner/VIPR) (Cheung, Gleixner & Steffy, "Verifying Integer Programming Results", IPCO 2017): a step-by-step proof that an independent program checks in exact rational arithmetic.

## Writing a certificate

With the `exact` feature (`cargo build --release --features exact`):

```sh
feasible model.mps --certificate model.vipr
python3 tools/vipr_check.py model.vipr
# VALID: objective in [4046995953/20000000, 4047/20], best solution 4047/20 (177 derivations)
```

or from Rust, `Model::write_certificate(&opts, file)`, which solves the model and writes the proof.

For an optimal MIP the certificate proves that the listed solution is feasible (exactly: every constraint and integrality holds with rational arithmetic) and that no solution is better by more than the MIP gap. When all objective coefficients are integers on integer variables the proof is exact: the claimed range is a single value. For an infeasible MIP it proves that no solution exists.

## What the checker verifies

`tools/vipr_check.py` is a short, separate implementation of the format in Python, sharing no code with the solver. It reads every number as an exact fraction and checks that:

- the solution satisfies every constraint and every integrality requirement exactly, and attains the claimed objective value;
- every derived constraint follows from earlier ones: as a nonnegative combination of rows and bounds (each leaf of the search tree: the objective is at least the bound), by rounding (Chvátal–Gomory), or by *unsplitting* the two sides of a branching `x <= k` / `x >= k + 1`;
- the final constraint proves the claim without any branching assumption left.

The certificates are written to the VIPR 1.0 specification, and `tools/vipr_check.py` accepts that project's example certificate and rejects corrupted ones; they have not been run through the VIPR project's own C++ checker (`viprchk`). The checker streams the file and drops each derived constraint after its last use, so certificates of several gigabytes check in a few megabytes of memory (slowly: tens of minutes per gigabyte).

## How the proof is built

The model is first solved as usual. A separate branch-and-bound then re-proves the result with only steps the format can express, so the proof does not depend on the fast solver's presolve, conflict learning or heuristics being correct:

- **Bounds and coefficients**: domain propagation on the original rows tightens variable bounds, and big-M rows `r(x) + c y <= b` (binary `y`) get the smallest valid coefficient, each derived exactly (a combination of rows and bounds, rounded for integer variables; a tightened row from the split on `y`).
- **Cutting planes**: rounds of Gomory mixed-integer, MIR, cutset (network) and implied-bound cuts at the root. Each is certified from the integer split it comes from (`pi x <= k` or `pi x >= k + 1`): on each side an LP proves the cut, and the two sides are unsplit. The cut's right-hand side is the weaker of the two proven values, so it is exactly valid even if the floating-point cut was not. The rounds stop when they gain little relative to the remaining gap.
- **Leaves**: the node LP's duals, read as exact binary fractions (or the exact duals of its basis when those fall short), combine rows and bounds into "the objective is at least the bound"; the few round-off mismatches no bound can absorb are repaired exactly. Infeasible nodes get a Farkas proof from an elastic LP.
- **Branching**: strong branching with pseudocosts chooses the variable; the certificate records each branching as two assumptions and unsplits them.
- **Objective lattices**: when the objective only takes values on a lattice (integer costs on integer variables, or one variable defined by an equation over integers), the search only has to prove a bound above the next lattice point down, and rounding makes the claim exact.

Because the proof search is separate and has fewer tools than the solver, it can take far longer than the solve. `Options::time_limit` (`--time-limit`) bounds the solve and the proof together, `Options::node_limit` the proof's nodes, and an `Interrupt` (Ctrl-C in the CLI) stops it; a proof that stops early is an error, and the CLI then leaves no file behind (it writes `FILE.partial` and renames it when complete).

Numbers are read as the decimals they were written as (0.9 is 9/10, not the nearest binary fraction), so models with decimal data keep their exact solutions.
