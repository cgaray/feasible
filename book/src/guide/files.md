# Model files

`feasible` reads and writes the two common text formats for LP, QP, MIP, and MIQP models:

- **MPS**, free and fixed format: the column-oriented standard used by most solvers and by the MIPLIB and Netlib collections.
- **CPLEX LP**: an algebraic format that is easier to read and write by hand.

```rust,noplayground
use feasible::Model;
use feasible::io::MpsFormat;

let m = Model::read("plan.mps")?;                  // format from the extension
let m = Model::read_mps("old.mps", MpsFormat::Fixed)?;
let m = Model::read_lp("plan.lp")?;

m.write_mps("out.mps", MpsFormat::Free)?;
m.write_lp("out.lp")?;
```

`Model::read` treats `.lp` as LP format and anything else as free MPS. Names of the model, variables and constraints are kept in both directions. To parse from a string instead of a file, use `feasible::io::mps::parse(text, format)` and `feasible::io::lp::parse(text)`.

## A round trip

```rust,noplayground
{{#include ../../../examples/files.rs:roundtrip}}
```

The LP file it writes looks like this:

```text
\* Problem: shop *\

Maximize
 obj: + 5 tables + 4 chairs

Subject To
 wood: + 6 tables + 4 chairs <= 24

Bounds
 0 <= chairs <= 10

Generals
 chairs

End
```

## Conventions

- **Objective constant.** In MPS, a right-hand side on the objective row is read as minus the objective constant, the same convention most solvers use.
- **Compressed files.** The [command line](../cli.md) reads `.mps.gz` and `.lp.gz` through the system `gzip`; the library functions read plain text.
