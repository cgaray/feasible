# Command line

The `feasible` command solves a model from an MPS or LP file:

```sh
feasible model.mps
feasible model.lp --time-limit 60 --threads 4
feasible model.mps.gz --print-solution
```

Install it with `cargo install feasible`, or download a prebuilt archive for Linux, macOS or Windows from the GitHub releases.

## Options

```text
{{#include cli-help.txt}}
```

## Output

The output is one `key: value` line per item, easy to read and to parse:

```text
status: optimal
objective: 2.100000000000e1
iterations: 2
nodes: 0
time: 0.000183
parse_time: 0.000041
```

`status` is one of `optimal`, `infeasible`, `unbounded`, `time_limit`, `iteration_limit`, `node_limit` or `error` (followed by a `message:` line). `--check` adds the largest bound, row and dual violations of the solution measured on the original model, and the certified bound for LPs. `--exact` prints `objective_exact:` as a fraction.

The exit status is 0 whenever the solver finished, whatever the status, 1 on a read or solver error, and 2 on invalid arguments.
