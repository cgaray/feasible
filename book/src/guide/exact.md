# Exact solving

Floating-point arithmetic rounds. For almost all models that does not matter, but some LPs and MIPs are so ill-conditioned that an ordinary solver reports a wrong optimum, or calls a feasible model infeasible. With the `exact` feature, `Model::solve_exact` returns the **exact rational** LP or MIP optimum, proven.

```toml
feasible = { version = "0.4", features = ["exact"] }
```

```rust,noplayground
{{#include ../../../examples/exact.rs:solve}}
```

## What "exact" means

Every `f64` in the model is a rational number (a binary fraction), and the solver works with exactly those numbers: `0.1` in the model means the `f64` nearest to 0.1, which is `3602879701896397 / 36028797018963968`. The answer is the exact optimum of that model:

- `ExactOutcome::Optimal`: values, duals, reduced costs and objective as `BigRational`, verified to satisfy primal feasibility, dual feasibility and complementary slackness exactly.
- `ExactOutcome::Infeasible`: an exact Farkas certificate, a combination of the constraints that proves no solution exists.
- `ExactOutcome::Unbounded`: an exact feasible point and an exact improving ray.

## How it works

Solving everything in rational arithmetic would be very slow. Instead, `solve_exact` uses **iterative refinement** (Gleixner, Steffy and Wolter, 2016): it solves in floating point, computes the remaining error exactly, solves a scaled correction problem in floating point again, and repeats until the error is zero. The final basis is then verified with exact linear algebra (a sparse LU factorization modulo a prime and p-adic lifting).

On the 93 Netlib LPs this is typically 2 to 5 times slower than the floating-point solve, and much slower on LPs whose exact solutions have very large numerators and denominators (some have over 20,000 digits).

## Limitations

- Linear and mixed-integer linear programs only. Models with quadratic objectives or quadratic/conic constraints return `Error::Unsupported`.
- The model's data are the `f64` values you pass. Decimal data such as `0.1` are not exact in binary; reproducing a decimal model digit for digit would need rational input.
- `time_limit` is checked between refinement rounds and branch-and-bound nodes, not inside a single exact LU factorization.
