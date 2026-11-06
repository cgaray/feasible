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

The certificates follow the VIPR 1.0 specification, so the VIPR project's own C++ checker (`viprchk`) can serve as a second, independent check; `tools/vipr_check.py` accepts that project's example certificate and rejects corrupted ones.

## How the proof is built

The model is first solved as usual. A separate, deliberately simple branch-and-bound then re-proves the result with only steps the format can express: LP bounds, branching and unsplitting. Presolve, cutting planes, conflict learning and heuristics take no part, so the proof does not depend on them being correct. At each leaf, the duals of the optimal basis are computed exactly (rational arithmetic) from the LP's basis, so that the combination of rows and bounds equals the objective exactly; infeasible nodes get an exact Farkas proof from the basis of an elastic LP.

Numbers are read as the decimals they were written as (0.9 is 9/10, not the nearest binary fraction), so models with decimal data keep their exact solutions.

Because the proof search has no cuts, it can take far longer than the solve on hard models; `Options::node_limit` bounds it.
