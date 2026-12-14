# Exact solving

Floating-point arithmetic rounds. For almost all models that does not matter, but some LPs and MIPs are so ill-conditioned that an ordinary solver reports a wrong optimum, or calls a feasible model infeasible. With the `exact` feature, `Model::solve_exact` returns the **exact rational** LP or MIP optimum, proven.

```toml
feasible = { version = "0.5", features = ["exact"] }
```

```rust,noplayground
{{#include ../../../examples/exact.rs:solve}}
```

## What "exact" means

Every `f64` in the model is a rational number (a binary fraction), and the solver works with exactly those numbers: `0.1` in the model means the `f64` nearest to 0.1, which is `3602879701896397 / 36028797018963968`. The answer is the exact optimum of that model:

- `ExactOutcome::Optimal`: values, duals, reduced costs and objective as `BigRational`, verified to satisfy primal feasibility, dual feasibility and complementary slackness exactly.
- `ExactOutcome::Infeasible`: an exact Farkas certificate, a combination of the constraints that proves no solution exists.
- `ExactOutcome::Unbounded`: an exact feasible point and an exact improving ray.

## Decimal data

That reading can change the answer of a model written in decimals. Three balance rows with coefficients `0.1`, `0.2` and `-0.3` on one variable `p` cancel as written and leave `p` free. As `f64`s they sum to `5.6e-17 p = 0`, which fixes `p` at zero: the exact optimum of the stored model is 0 where the model that was meant has 10.

`Options::exact_decimal(true)` reads each `f64` as the shortest decimal that rounds to it, which can differ from the number that was typed or parsed (`0.1` is `1/10`), and solves that model exactly. Values, duals and certificates are exact for the decimal model.

```rust,noplayground
let opts = Options::default().exact_decimal(true);
let outcome = model.solve_exact(&opts)?;
```

For LP or MPS text use `io::DecimalModel::parse` and its `solve_exact` method, or the CLI's `--exact`. This checks the source literals and rejects unsupported precision. A model already read with `Model::read` retains only binary64 values.

The Rust builder combines duplicate linear terms as binary numbers with one rounding per coefficient. Pass each contribution separately. `sum_coefficients` gives the same result for a single group. Neither operation can recover digits lost before the call. A number produced by floating-point arithmetic (`0.1 + 0.2`) has no shorter decimal than its own digits and is read as itself.

## How it works

Solving everything in rational arithmetic would be very slow. Instead, `solve_exact` uses **iterative refinement** (Gleixner, Steffy and Wolter, 2016): it solves in floating point, computes the remaining error exactly, solves a scaled correction problem in floating point again, and repeats until the error is zero. The final basis is then verified with exact linear algebra (a sparse LU factorization modulo a prime and p-adic lifting).

On the 93 Netlib LPs this is typically 2 to 5 times slower than the floating-point solve, and much slower on LPs whose exact solutions have very large numerators and denominators (some have over 20,000 digits).

## Limitations

- Linear and mixed-integer linear programs only. Models with quadratic objectives or quadratic/conic constraints return `Error::Unsupported`.
- `exact_decimal` needs the model to become integral within `2^53` after scaling by powers of ten; a model with many decimal places next to large numbers returns `Error::Unsupported`.
- `time_limit` is checked between refinement rounds and branch-and-bound nodes, not inside a single exact LU factorization.
