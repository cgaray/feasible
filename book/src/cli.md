# Command line

The `feasible` command solves, inspects and converts model files in MPS or CPLEX LP format, plain or gzip-compressed:

```sh
feasible model.mps
feasible model.lp.gz --time-limit 60 --threads 4
feasible model.mps --output model.sol
feasible info model.mps.gz
feasible convert model.mps model.lp
```

Install it with `cargo install feasible`, or download a prebuilt archive for Linux, macOS or Windows from the GitHub releases.

## Solving

On a terminal, `feasible` shows a summary of the model, a live progress table for MIPs and the result:

```text
feasible 0.1.0 · rout.mps.gz
  MIP  291 rows · 556 columns (300 binary, 15 integer) · 2,431 non-zeros

       time        nodes       open       best solution               bound       gap
r      34ms            1          0                   —          982.172857         —
*     248ms        1,019        954             1302.15          1010.09623    22.43%
*     459ms       13,935     12,523             1084.08          1033.81956     4.64%
*     979ms       37,881     25,478             1079.19          1050.79537     2.63%
*     1.63s       57,107     23,775             1077.56          1061.81441     1.46%

  ✓ optimal  1077.56
    2.55s · 82,222 nodes · 1,622,847 simplex iterations
```

Rows marked `*` report a new best solution, `r` the root node after its cutting planes; plain rows are written about once a second. `bound` is the proven bound on the optimum, and `gap` the relative distance between the two.

Press **Ctrl-C** to stop: the solve ends at once and reports the best solution found so far (status `interrupted`). A second Ctrl-C exits immediately.

`--output FILE` writes the solution as `name value` lines (with the status and objective as `#` comments), and `--print-solution` prints its non-zero values.

## Machine-readable output

When the output is not a terminal (in a pipe or a script), or with `--format kv`, the result is one `key: value` line per item:

```text
status: optimal
objective: 2.100000000000e1
iterations: 2
nodes: 0
time: 0.000183
parse_time: 0.000041
```

`--format json` prints one JSON object instead:

```json
{"status": "optimal", "objective": 202.35, "bound": 202.35, "iterations": 0, "nodes": 1, "time": 0.002047, "parse_time": 0.000360}
```

`status` is one of `optimal`, `infeasible`, `unbounded`, `time_limit`, `iteration_limit`, `node_limit`, `interrupted` or `error` (followed by a `message:` line). `--check` adds the largest bound, row and dual violations of the solution measured on the original model, and the certified bound for LPs. `--exact` prints `objective_exact:` as a fraction.

The exit status is 0 whenever the solver finished, whatever the status, 1 on a read or solver error, and 2 on invalid arguments.

## Inspecting and converting

`feasible info FILE` prints the size and structure of a model: row types and the ranges of the matrix, cost, bound and right-hand-side coefficients (widely spread ranges hint at numerical trouble).

`feasible convert IN OUT` rewrites a model in the format given by the output file's extension (`.lp` or `.mps`); the input may be compressed.

## Options

```text
{{#include cli-help.txt}}
```
