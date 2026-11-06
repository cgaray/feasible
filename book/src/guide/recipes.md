# Modeling recipes

Most of the work in optimization is turning rules into linear constraints. These recipes cover the common ones; each is part of [`examples/recipes.rs`](https://github.com/cgaray/feasible/blob/main/examples/recipes.rs), which solves them and checks the answers (`cargo run --release --example recipes`).

## Fixed costs: no production without a setup

A binary decides whether a machine (a facility, a route, a product line) is used; production is only possible if it is, and using it costs a fixed amount.

```rust,noplayground
{{#include ../../../examples/recipes.rs:fixed_charge}}
```

The coefficient linking the two ("big-M") should be the smallest bound you know: here the machine's capacity. A loose M (say 10⁶) is still correct but makes the LP relaxation weak, so the search takes far longer, and very large values invite numerical trouble.

## Lateness: every day of delay costs, early finishing is not allowed

A delay variable per job is at least the amount by which it finishes after its due date (and at least zero); its cost in the objective makes the solver keep it as small as possible. "Not early" is a plain lower bound on the start.

```rust,noplayground
{{#include ../../../examples/recipes.rs:lateness}}
```

If early finishing is allowed but costs storage, add an "early" variable the same way (`early >= due - finish`) with the storage cost in the objective.

## Either–or: at least one of two constraints

One binary chooses which constraint is enforced; the other is relaxed by its largest possible violation.

```rust,noplayground
{{#include ../../../examples/recipes.rs:either_or}}
```

The same pattern gives "at least k of n constraints" (n binaries summing to at least k) and "if this then that" (relax the second constraint when the first one's binary is 0).

Big-M disjunctions are easy to write but weak: the LP relaxation can satisfy both relaxed constraints with a fractional binary. When the alternatives are polyhedra with known bounds, the extended (Balas) formulation, which gives each alternative its own copy of the variables scaled by its binary, is as strong as possible, at the price of more variables; it pays off when the disjunction is central to the model.

## Piecewise-linear costs

A cost that changes slope with volume is a sum of segment variables, each bounded by its segment's length.

```rust,noplayground
{{#include ../../../examples/recipes.rs:piecewise}}
```

With increasing slopes (convex costs) this is all it takes. With decreasing slopes (volume discounts) the solver would fill the cheap later segment first, so each segment needs a binary that forces the previous one to be full. The *incremental* formulation does this with one binary per breakpoint:

```rust,noplayground
{{#include ../../../examples/recipes.rs:volume_discount}}
```

It is *locally ideal*: every vertex of its LP relaxation already satisfies the integrality requirements, so the solver gets the strongest possible bound from it. The textbook alternative (a weight per breakpoint, with binaries choosing the active segment) is much weaker. Vielma's survey [*Mixed Integer Linear Programming Formulation Techniques*](https://juan-pablo-vielma.github.io/publications/Mixed-Integer-Linear-Programming-Formulation-Techniques.pdf) (SIAM Review, 2015) compares the options, including logarithmic formulations that need only log₂(segments) binaries.

## Soft constraints: violations at a price

A constraint that may be violated gets a non-negative slack variable with a cost in the objective.

```rust,noplayground
{{#include ../../../examples/recipes.rs:soft}}
```

Use soft constraints sparingly in MIPs: an objective made of many penalized slacks gives weak LP bounds (the relaxation spreads small violations everywhere), which is one of the most common reasons a model solves slowly. When a rule is really a hard requirement, keep it hard; when you need to know *whether* the hard version is feasible, solve that first, then minimize violations separately.
