<div class="hero">

# feasible

<p class="tagline">A fast linear, quadratic, and mixed-integer programming solver, written in Rust. Pure Rust, no C/FFI, dual licensed MIT or Apache-2.0.</p>

<div class="pills"><span>LP</span><span>QP</span><span>QCP / SOCP</span><span>MIP</span><span>MIQP</span><span>dual simplex</span><span>interior point</span><span>PDLP</span><span>branch-and-cut</span><span>exact rational mode</span></div>

</div>

`feasible` solves problems of the form

\\[ \min_x \; \tfrac{1}{2} x^\mathsf{T} Q x + c^\mathsf{T} x \quad \text{subject to} \quad \ell_r \le A x \le u_r,\quad \ell \le x \le u,\quad x_j \in \mathbb{Z} \text{ for } j \in I \\]

where \\(Q \succeq 0\\) is an optional positive semidefinite quadratic objective matrix and some or none of the variables are required to be integers. It is a library first, with an idiomatic Rust API, and also ships a command-line tool that reads MPS and LP files.

```rust,noplayground
{{#include ../../examples/quickstart.rs:model}}
```

<div class="cards">
<a href="getting-started.html"><strong>Getting started</strong><span>Install, build a first model, read the answer.</span></a>
<a href="guide/solving.html"><strong>Solving and options</strong><span>Methods, limits, threads, warm starts.</span></a>
</div>

## What is inside

- **Linear programs:** a dual simplex with steepest-edge pricing, bound flipping and parallel pivot selection, an interior-point (barrier) method, and a first-order method (PDLP), with presolve and crossover. On multi-core machines the simplex and barrier race, and the first to finish wins.
- **Mixed-integer & conic programs:** parallel branch-and-bound with strong and reliability branching, outer approximation for convex MIQP, an interior-point method for quadratic and second-order cone constraints, indicator and SOS1/SOS2 constraints, cutting planes at the root and in the tree, conflict analysis, symmetry handling, solution pools, restarts, and primal heuristics.
- **Checkable answers:** every LP solution carries duals, a basis, sensitivity intervals, and a rigorously rounded dual bound; an optional exact mode returns the exact rational LP or MIP optimum with checkable VIPR certificates (`feasible verify`).

## Use cases

The Rust examples show how to model three decisions.

- [Production planning](https://github.com/cgaray/feasible/blob/main/examples/recipes.rs) — Decide whether the profit from a production run covers the machine setup cost.
- [Job scheduling](https://github.com/cgaray/feasible/blob/main/examples/recipes.rs) — Schedule jobs on one machine in a fixed order to minimize late fees when early completion is forbidden.
- [Diet optimization](https://github.com/cgaray/feasible/blob/main/examples/sensitivity.rs) — Find the cheapest mix of foods that meets energy and protein requirements, then see how the cost changes when a requirement increases.

### Research use

[RunFROG](https://runfrog.de/) uses feasible for FROG reproducibility reports
in systems biology. The [project source](https://github.com/matthiaskoenig/fbc_curation)
shows how it integrates the solver.

For citation information, see [CITATION.cff](https://github.com/cgaray/feasible/blob/main/CITATION.cff).
