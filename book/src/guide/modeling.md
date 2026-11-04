# Building models

A `Model` holds variables (columns), constraints (rows), an objective and an optimization sense.

```rust,noplayground
use feasible::{LinExpr, Model, Sense};

let mut m = Model::new(Sense::Minimize);
```

## Variables

Each variable has bounds and an objective coefficient:

```rust,noplayground
let x = m.add_var(0.0.., 3.0);        // x >= 0, cost 3
let y = m.add_var(..=10.0, -1.0);     // y <= 10
let z = m.add_var(-5.0..=5.0, 0.0);   // -5 <= z <= 5
let f = m.add_var(.., 1.0);           // free
let k = m.add_var(7.0, 0.0);          // fixed at 7
```

Bounds accept any of these forms (the `IntoBounds` trait):

| Written as | Meaning |
|---|---|
| `..` | free: no bounds |
| `a..` | at least `a` |
| `..=b` | at most `b` |
| `a..=b` | between `a` and `b` |
| `v` | exactly `v` |
| `(a, b)` | between `a` and `b`, either may be `f64::INFINITY` / `NEG_INFINITY` |

Integer and binary variables have their own constructors, see [Integer variables](integer.md).

## Expressions

Variables combine into linear expressions with the usual operators, and `LinExpr` implements `Sum`:

```rust,noplayground
let e = 2.0 * x + y - 0.5 * z + 4.0;          // a constant is allowed
let total: LinExpr = [x, y, z].into_iter().sum();
let weighted: LinExpr = [x, y, z].iter().zip([1.0, 2.0, 3.0]).map(|(&v, w)| w * v).sum();
```

## Constraints

A constraint is an expression with bounds, using the same range forms:

```rust,noplayground
let capacity = m.add_constr(x + y + z, ..=100.0);     // <=
let demand   = m.add_constr(2.0 * x + y, 10.0..);      // >=
let balance  = m.add_constr(x - y, 0.0);               // =
let window   = m.add_constr(x + 2.0 * z, 1.0..=8.0);   // ranged
```

A constant in the expression moves to the bounds: `add_constr(x + 4.0, ..=10.0)` is `x <= 6`.

## The objective

Coefficients are set with the variable (`add_var(bounds, cost)`), changed with `set_obj`, or replaced all at once:

```rust,noplayground
m.set_objective(3.0 * x + 2.0 * y + 1.0);   // the constant becomes the objective offset
m.set_sense(Sense::Maximize);
```

## Changing a model

Everything can be changed after it is added, which together with [warm starts](solving.md#warm-starts) makes re-solving cheap:

```rust,noplayground
m.set_bounds(x, 0.0..=50.0);
m.set_constr_bounds(capacity, ..=120.0);
m.set_coef(capacity, z, 2.0);     // coefficient of z in the capacity row
m.set_obj(y, 2.5);
```

## Names

Names are optional; they are kept in [model files](files.md) and used by `--print-solution`:

```rust,noplayground
m.set_var_name(x, "steel");
m.set_constr_name(capacity, "capacity");
assert_eq!(m.var_by_name("steel"), Some(x));
```

## Inspecting a model

`num_vars`, `num_constrs`, `num_nonzeros`, `bounds(v)`, `obj(v)`, `constr_bounds(c)`, `coef(c, v)`, `column(v)` (the nonzeros of a variable) and `eval_objective` / `eval_activities` (for a given point) read the model back.
