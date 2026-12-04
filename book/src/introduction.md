<div class="hero">

# feasible

<p class="tagline">A fast linear, quadratic, and mixed-integer programming solver, written from scratch in Rust. Pure Rust, no C/FFI, dual licensed MIT or Apache-2.0.</p>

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
<a href="how-it-works/simplex.html"><strong>How it works</strong><span>The simplex method and branch-and-bound, step by step.</span></a>
<a href="performance.html"><strong>Performance</strong><span>Netlib LP and MIPLIB 2017 benchmark results.</span></a>
</div>

## What is inside

- **Linear programs:** a dual simplex with steepest-edge pricing, bound flipping and parallel pivot selection, an interior-point (barrier) method, and a first-order method (PDLP), with presolve and crossover. On multi-core machines the simplex and barrier race, and the first to finish wins.
- **Mixed-integer & conic programs:** parallel branch-and-bound with strong and reliability branching, convex QP/QCP/SOCP relaxations and outer approximation, indicator and SOS1/SOS2 constraints, cutting planes at the root and in the tree, conflict analysis, symmetry handling, solution pools, restarts, and primal heuristics.
- **Trustworthy answers:** every LP solution carries duals, a basis, sensitivity intervals, and a rigorously rounded dual bound; an optional exact mode returns the exact rational LP or MIP optimum with checkable VIPR certificates (`feasible verify`).

`feasible` is a clean-room implementation: it is built from the published literature and contains no code from other solvers.
