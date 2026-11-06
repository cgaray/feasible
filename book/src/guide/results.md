# Reading results

## The outcome

```rust,noplayground
match model.solve(&opts)? {
    Outcome::Optimal(sol) => { /* proven optimal */ }
    Outcome::Infeasible => { /* no point satisfies the constraints */ }
    Outcome::Unbounded => { /* the objective can improve without limit */ }
    Outcome::Stopped { limit, best } => { /* a limit was hit; best may hold a solution */ }
}
```

Shortcuts: `outcome.into_optimal()` returns `Option<Solution>`, `outcome.solution()` borrows the solution of `Optimal` or `Stopped`, and `outcome.is_optimal()` checks.

## The solution

| Call | Returns |
|---|---|
| `sol.objective()` | objective value, including the constant offset |
| `sol[v]`, `sol.value(v)`, `sol.values()` | variable values (in model order) |
| `sol.activity(c)` | the value of constraint `c`'s expression |
| `sol.dual(c)` | the dual value (shadow price) of `c`, LPs only |
| `sol.reduced_cost(v)` | the reduced cost of `v`, LPs only |
| `sol.basis()` | the optimal basis, LPs only; see [warm starts](solving.md#warm-starts) |
| `sol.stats()` | iterations, nodes, solve time and the best proven bound |
| `sol.certified_bound()` | a rigorously rounded bound on the optimum, LPs only |

### Duals and reduced costs

The **dual value** of a constraint is the rate at which the optimal objective changes as its bound moves, holding the optimal basis fixed: in the [first example](../getting-started.md), one more unit of wood is worth 0.75. The **reduced cost** of a variable is how much its objective coefficient would have to improve before it pays to move it off its bound.

Signs follow the model's sense: for a maximization, a binding `<=` constraint has a nonnegative dual. Together, the duals prove optimality: the bounds weighted by the duals add up to the optimal objective (*strong duality*).

```rust,noplayground
{{#include ../../../examples/sensitivity.rs:duals}}
```

### Basis status

`sol.basis()` gives each variable and constraint a `BasisStatus`: `Basic` (computed from the others), `AtLower` or `AtUpper` (sitting on a bound), `Free` (a free variable at zero) or `Fixed`. The [simplex chapter](../how-it-works/simplex.md) explains what the basis is.

### Certified bounds

Floating-point solvers make rounding errors. `sol.certified_bound()` recomputes a bound on the optimal value from the duals with outward-rounded interval arithmetic (Neumaier and Shcherbina, 2004), so it holds regardless of those errors: no feasible point can do better. When it agrees with `objective()` to many digits, the answer can be trusted to that many digits. For an exact answer, see [Exact solving](exact.md).

The bound needs every variable either to have a finite range (from its bounds or implied by the constraints) or a reduced cost of the right sign. When a variable is unbounded and its reduced cost is zero up to rounding, no finite proven bound follows, and `certified_bound()` returns `None`; this is common for basic variables without upper bounds.

## Why is my model infeasible?

When a model has no solution, `Model::compute_iis` finds an *irreducible infeasible subsystem* (IIS): constraints and variable bounds that cannot hold together, each one needed for that, so dropping or loosening any of them removes this conflict (there may be others). It is usually a handful of rows out of thousands, and points straight at the data error or the over-tight requirement.

```rust,noplayground
use feasible::{IisMember, Options};

if let Some(iis) = model.compute_iis(&Options::default())? {
    for m in &iis.members {
        match m {
            IisMember::Constr(c) => println!("constraint {:?}", model.constr_name(*c)),
            IisMember::Lower(v) => println!("lower bound of {:?}", model.var_name(*v)),
            IisMember::Upper(v) => println!("upper bound of {:?}", model.var_name(*v)),
        }
    }
}
```

On the command line, `feasible iis model.mps` prints the conflicting rows:

```text
✗ infeasible: these 3 cannot all hold  (1ms)
  budget         x + y <= 5
  need           x + 2 y >= 12
  bound          y <= 10
```

The search first solves an *elastic* LP (every constraint and bound may be violated at a price) whose duals point at the conflict, then shrinks that set with QuickXplain, checking feasibility with the solver; for MIPs the checks include integrality. A check that cannot be decided within its time limit keeps its element: the result is then still infeasible, but `Iis::minimal` is `false`.
