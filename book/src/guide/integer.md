# Integer variables

Mixed-integer programs (MIPs) require some variables to take whole-number values.

```rust,noplayground
let n = m.add_int_var(0.0..=10.0, 2.0);   // integer between 0 and 10
let b = m.add_bin_var(5.0);               // binary: 0 or 1
m.set_integer(x, true);                    // make an existing variable integer
```

Nothing else changes: the same `solve` call detects the integer variables and runs branch-and-bound. For a model with integers, `solve` returns:

- `Outcome::Optimal(sol)` when the best solution is proven optimal within the relative gap `Options::mip_gap` (default `1e-6`);
- `Outcome::Stopped { limit, best }` when a time or node limit stops the search, with the best solution found so far (if any);
- `Outcome::Infeasible` when no integer solution exists.

`sol.stats().best_bound` is the proven bound on the optimum; together with `sol.objective()` it gives the remaining gap of a stopped search. Duals, reduced costs and basis are not defined for a MIP and return `None`.

## Example: a knapsack

```rust,noplayground
{{#include ../../../examples/integer.rs:model}}
```

Run with `cargo run --release --example integer`.

## Starting solutions

If you know a feasible solution, pass it as `Options::mip_start` (one value per variable, in model order). Its integer values are fixed and the remaining LP is solved to complete it; if the result is feasible it becomes the first incumbent, and the search only looks for something better.

## Getting good performance

- **Bound the integer variables.** Tight finite bounds make the LP relaxation stronger. A big-M constraint `x <= M * b` is only as good as `M` is small.
- **Use threads.** `Options::threads` (default: all cores) runs the tree search in parallel; it is usually the largest single speedup on hard models.
- **Accept a gap.** `mip_gap = 1e-4` (0.01%) often finishes much sooner than the default `1e-6` on large models.
- **Give it a start.** A `mip_start` from a heuristic of your own lets the search prune from the first node.

What branch-and-bound does, step by step: [Branch-and-bound and cutting planes](../how-it-works/branch-and-bound.md).
