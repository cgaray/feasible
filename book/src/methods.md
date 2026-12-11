# How it works

The methods behind each problem class, with the papers they come from.

## Linear programs
- Dual simplex with dual steepest-edge pricing, bound-flipping ratio test with
  Harris tolerances, cost perturbation, bound shifting, dual-feasibility repair,
  dual phase 1 on an auxiliary boxed problem, primal clean-up and a polishing
  pass with tightened dual tolerances (Koberstein 2005; Maros 2003).
- Infeasibility and unboundedness are only reported with verified certificates
  (Farkas proof / improving ray), not on a tolerance guess.
- Sparse LU: singleton passes, Markowitz threshold pivoting, Forrest–Tomlin
  updates, hypersparse triangular solves (Suhl & Suhl 1990; Forrest & Tomlin
  1972; Gilbert & Peierls 1988; Hall & McKinnon 2005).
- Power-of-two geometric/equilibration scaling; dual tolerances held in unscaled units.
- Interior point (barrier): Mehrotra predictor–corrector with Gondzio
  correctors on the bounded formulation (with automatic dualization for tall
  LPs), regularized normal equations with an AMD ordering and a supernodal
  left-looking Cholesky (register-blocked kernel, threaded dense updates),
  dense-column handling via Sherman–Morrison–Woodbury + PCG, and crossover
  (Megiddo; Bixby & Saltzman) to an optimal basis (Mehrotra 1992; Gondzio 1996;
  Altman & Gondzio 1999; Amestoy, Davis & Duff 1996; Ng & Peyton 1993;
  Andersen & Ye 1996).
- Presolve with full primal, dual and basis postsolve: empty/redundant/forcing
  rows, singleton rows, fixed/empty/dominated columns (incl. domination via
  implied dual bounds), implied-free column singletons, doubleton equations,
  aggregation, duplicate columns (Andersen & Andersen 1995).
- Restarted Halpern PDLP first-order solver (`Method::Pdlp` / `--pdlp`) with
  Ruiz + Pock–Chambolle diagonal preconditioning, adaptive primal weight, and
  simplex crossover, plus basis sensitivity analysis (`Model::sensitivity` /
  `--sensitivity`).
- Concurrent LP: dual simplex, barrier + crossover (with PDLP fallback on
  barrier numerical failure), and further simplex variants race in parallel
  threads; the first result wins.

## Quadratic and conic programs
- General sparse convex quadratic programming (`min / max c^T x + 0.5 * x^T Q x`
  with symmetric PSD `Q`, `Model::add_quad_term` / `Model::add_hessian_entry`,
  CPLEX LP `[ ... ] / 2`, and MPS `QUADOBJ` / `QMATRIX`): Mehrotra
  predictor–corrector interior-point method with Gondzio multiple centrality
  correctors, Ruiz power-of-two equilibration, singleton/forcing-row presolve
  with dual postsolve, supernodal `faer`-accelerated quasi-definite `L D L^T`
  factorization (Vanderbei 1995; Altman & Gondzio 1999; Davis 2005) with
  unregularized iterative refinement, and automatic non-convexity detection.
- Convex quadratically constrained & second-order cone programming (QCP / SOCP
  / MIQCP via `Model::add_quad_constr`, `Model::add_soc_constr`, CPLEX LP
  quadratic rows, and MPS `QCMATRIX`/`QSECTION`/`CSECTION`): homogeneous
  self-dual interior-point method with Nesterov–Todd scaling (Goulart & Chen
  2024), each quadratic constraint written as a second-order cone with its
  square completed, cone scalings kept sparse by a rank-two expansion; plus native binary
  indicator implications (`Model::add_indicator`) and `SOS1`/`SOS2` sets
  (`Model::add_sos1`, `Model::add_sos2`).
- Convex mixed-integer quadratic programming (MIQP): single-tree Outer
  Approximation with disaggregated diagonal epigraphs, Frangioni–Gentile
  perspective cuts for semi-continuous variables (extended to non-diagonal
  Hessians via Gershgorin `Q = D + R` splitting), branch-and-bound over
  continuous convex QP relaxations with node-level bound propagation,
  pseudocost branching with diagonal Hessian curvature tie-breaking, and
  rounding + fixed-integer QP polishing heuristics.

## Mixed-integer programs
- Parallel branch-and-bound (all cores): shared best-bound node heap with
  plunging, shared incumbent, global bounds, pseudocosts and conflicts; one LP
  engine per worker reused across nodes.
- Pseudocost branching initialized by strong branching; domain propagation;
  reduced-cost fixing; conflict analysis by dual proofs (Witzig, Berthold &
  Heinz 2017).
- MIP presolve: alternating MIP and LP presolve rounds with activity-based
  bound tightening, GCD row normalization, set-row subsumption, 2-SAT binary
  conflict probing, clique tightening, coefficient tightening, primal implied
  integers, dual fixing, and binary probing (Savelsbergh 1994).
- Root cutting planes: Gomory mixed-integer, complemented MIR with row
  aggregation and variable-bound substitution (Marchand & Wolsey 2001),
  lifted knapsack covers (Gu, Nemhauser & Savelsbergh 1998), clique cuts from
  a conflict graph (Atamtürk, Nemhauser & Savelsbergh 2000), zero-half cuts
  (Caprara & Fischetti 1996); parallelism filtering, purging of non-binding
  cuts (kept for propagation).
- MIP starts (`Options::mip_start`): a known solution is completed by an LP
  and used as the initial incumbent / cutoff; `Options::pool_limit` retains up
  to `N` distinct incumbents (`Solution::pool`); `Model::solve_exact` solves
  both LPs and MIPs in exact rational arithmetic.
- Primal heuristics: simple rounding, ZI-Round, fractional diving, Feasibility
  Pump 2.0 with constraint propagation and backtracking (Fischetti, Glover &
  Lodi 2005), RINS (Danna, Rothberg & Le Pape 2005), RENS (Berthold 2014).
