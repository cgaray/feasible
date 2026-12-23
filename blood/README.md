# feasible in Blood

Two packages written in [Blood](https://github.com/anomalyco/blood), next to the Rust crate and
independent of it. Blood is early pre-alpha and breaks compatibility between releases; this code
is written for v0.0.19.

| Package | What it is |
|---|---|
| [`solver`](solver) | A port of feasible's core: an LP and MIP solver with an MPS reader and a command line |
| [`matrix`](matrix) | A dense matrix library: products, LU, Cholesky, QR, least squares, eigenvalues, SVD |

```sh
cd blood
blood check && blood test
blood build feasible.main -o build/feasible
build/feasible ../bench/fixtures/afiro.mps
```

## Solver

It reads MPS (free or fixed) and CPLEX LP files, gzipped or not, from a file or standard input. The
command line is the Rust one: `solve`, `info`, `iis`, `convert`, `completions` and `mcp`, with the
same options, output (human, `key: value` or JSON) and exit codes. `build/feasible --help` lists them.
The tree search for linear models with integers runs on `-j` threads (default: all cores, at most 16);
everything else runs on one.

- **LP**: presolve and postsolve (`presolve.blood`), bounded dual and primal simplex
  (`simplex.blood`, `lu.blood`), interior point (`ipm.blood`) and PDLP (`pdlp.blood`) with crossover,
  sensitivity ranges.
- **Exact LP** (`exact.blood`, `--exact`): rational optima, Farkas proofs and rays, with the file's
  numbers read as decimals.
- **MIP** (`mip.blood`): branch and cut with bound propagation, pseudocosts and probing, and clique,
  cover, flow cover, mixed-integer rounding and Gomory cuts (`cut*.blood`); conflict learning
  (`mip_learn.blood`), symmetries (`mip_symmetry.blood`), feasibility jump, dives and neighbourhood
  searches (`mip_fj.blood`, `mip_heur.blood`), and restarts. It works on the model reduced by `mip_presolve*.blood`: bound and coefficient tightening, dual fixing, probing,
  set rows and cliques, in rounds with the LP presolve. An answer that fails its check in the
  original model is found again without presolve.
- **Quadratic and conic** (`qp*.blood`): convex QP, quadratic and second-order cone constraints,
  indicators, ordered sets, and all of these with integers. MIQPs use branch and bound only, without
  the crate's outer approximation, so portfolio models with a cardinality limit are much slower.
- **Threads** (`mip_threads.blood`): after the first nodes each thread searches with its own copy of
  the tree. They share points and hand open nodes to threads that have none.
- **Infeasible models** (`iis.blood`, `feasible iis`): a minimal set of constraints and bounds that
  cannot all hold.
- **MCP server** (`mcp_*.blood`, `feasible mcp`): the Rust server's tools.
- **Exact MIPs** (`ex_mip.blood`): the exact optimum, or a proof by exhaustion that there is none.
- **Certificates** (`vipr_*.blood`): VIPR 1.0 proofs of LP and MIP results, and a checker that shares
  nothing with the solver but the integer type.
- **Files** (`io*.blood`): readers and writers for MPS and LP.
- **Checks** (`certify.blood`, `api.blood`): `optimal` needs a feasible point in the unscaled model
  (and, for an LP, a matching dual bound), `infeasible` a Farkas proof, `unbounded` a ray. An answer
  that fails its check is an error, not an answer. For conic models `infeasible` and `unbounded` rest
  on certificates that hold to a tolerance, as in Rust.

Not ported yet: threads outside the tree search; an iteration limit for MIPs; the progress table and the solver log of
`--verbose`; and the Python and WebAssembly bindings. What isn't supported is refused, never answered
as something else: on the command line also `--barrier`, `--pdlp` and a `--node-limit` of 0 for linear
models with integers, and `--seed` for all other models.

On the Netlib LPs it agrees with the Rust solver. Of the 20 MIPLIB instances in the `mip` set it
finishes 14 or 15 in 20 seconds on one thread, as the Rust solver does with 15, and 15 on four
threads, against 16.

`compare.py` checks it against the Rust binary, on model files or on random small models:

```sh
python3 -I compare.py build/feasible ../target/release/feasible --random 1000
```

## Matrix

```rust
let a = matrix.Matrix.from_rows([[2.0, 1.0], [1.0, 3.0]])?
let x = a.solve([3.0, 5.0])?          // a x = b
let e = a.eigen_symmetric()?          // e.values, e.vectors
let s = a.svd()?                      // s.u, s.values, s.v
let f = a.lu()?                       // keep it to solve for many right-hand sides
```

Sizes that don't fit, singular systems and the like fail with `matrix.Error`. `blood map --sig
'matrix.*'` lists every function. The solver doesn't use this library: its matrices are sparse.
