# Getting started

## Install

As a library, add it to `Cargo.toml`:

```toml
[dependencies]
feasible = "0.5"
```

The default build pulls in a few crates: `faer` for dense linear algebra, `flate2` for gzipped model files, `serde_json`, and `ctrlc` outside WebAssembly. Exact rational solving, which adds the `num` crates, is behind a feature:

```toml
feasible = { version = "0.5", features = ["exact"] }
```

The command-line tool installs with Homebrew or Cargo:

```sh
brew install cgaray/tap/feasible   # macOS and Linux, with man pages and shell completions
cargo binstall feasible            # prebuilt binary for Linux, macOS or Windows
cargo install feasible             # build from source
```

Prebuilt archives are also on the GitHub releases page, each with a `SHA256SUMS` file.

See [Command line](cli.md) for how to use it.

`feasible` needs Rust 1.88 or newer.

## A first model

A furniture shop makes tables and chairs. A table earns 5 and a chair 4. A table uses 6 units of wood and 1 hour of labour, a chair 4 units of wood and 2 hours; 24 units of wood and 6 hours are available. How many of each should it make?

\\[
\begin{aligned}
\text{maximize}\quad & 5x + 4y\\
\text{subject to}\quad & 6x + 4y \le 24\\
& x + 2y \le 6\\
& x,\ y \ge 0
\end{aligned}
\\]

```rust,noplayground
{{#include ../../examples/quickstart.rs}}
```

Run it with `cargo run --example quickstart` from a checkout:

```text
profit  21.0000
tables  3.0000
chairs  1.5000
wood    0.7500
labour  0.5000
bound   Some(21.000000000000025)
```

Three things to notice:

- **Variables and constraints are handles.** `add_var` returns a `Var` and `add_constr` a `Constr`; you use them to build expressions and to read results (`sol[x]`, `sol.dual(wood)`).
- **Bounds are Rust ranges.** `0.0..` is "at least 0", `..=24.0` is "at most 24", `2.0..=5.0` is a range, and a plain number fixes the value (for constraints: an equation).
- **The result says what happened.** `solve` returns an [`Outcome`](guide/results.md): optimal, infeasible, unbounded, or stopped by a limit with the best solution found. Errors (`Error`) are reserved for numerical failure.

The duals say that one more unit of wood would raise the profit by 0.75, and one more labour hour by 0.5: these are the *shadow prices* of the two resources. The last line is a [certified bound](guide/results.md#certified-bounds): no plan can earn more than 21.000000000000025, whatever rounding errors the solver made.

## Next steps

- Whole-number decisions (you cannot sell 1.5 chairs): [Integer variables](guide/integer.md).
- Time limits, threads, methods: [Solving and options](guide/solving.md).
- Models in MPS or LP files: [Model files](guide/files.md) and the [command line](cli.md).
