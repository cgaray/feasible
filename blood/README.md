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

It reads free-format MPS (`.mps`, `.mps.gz`) and prints the same `key: value` lines as the Rust
command line.

- **LP** (`simplex.blood`, `lu.blood`): bounded dual simplex with steepest-edge pricing and bound
  flipping, primal simplex with Devex pricing, a sparse LU with product-form updates.
- **MIP** (`mip.blood`): branch and bound with bound propagation, pseudocosts and probing.
- **Checks** (`certify.blood`): `optimal` needs a feasible point in the unscaled model (and, for an
  LP, a matching dual bound), `infeasible` a Farkas proof, `unbounded` a ray. An answer that fails
  its check is reported as `unproven`.

Not ported: presolve, cuts, the interior-point and PDLP methods, quadratic and conic models, SOS and
indicator constraints, exact arithmetic and certificates, symmetry, conflict learning, the LP file
format, MPS writing, sensitivity, IIS, threads, the MCP server, and the Python and WebAssembly
bindings. A file that needs one of them is refused, never solved as something else.

On the Netlib LPs it agrees with the Rust solver. MIPs are much weaker without cuts and presolve: of
the 20 MIPLIB instances in the `mip` set, it finishes 7 in 8 seconds, against 12 for the Rust solver
on one thread.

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
