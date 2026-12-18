# Command line

The `feasible` command solves, inspects and converts model files in MPS or CPLEX LP format, plain or gzip-compressed:

```sh
feasible model.mps
feasible model.lp.gz --time-limit 60 --threads 4
feasible model.mps --output model.sol
feasible info model.mps.gz
feasible convert model.mps model.lp
```

Install it with any of:

```sh
brew install cgaray/tap/feasible   # macOS and Linux, with man pages and shell completions
cargo binstall feasible            # prebuilt binary for Linux, macOS or Windows
cargo install feasible             # build from source
```

Prebuilt archives are also on the GitHub releases page, each with a `SHA256SUMS` file.

## Solving

On a terminal, `feasible` shows a summary of the model, a live progress table for MIPs and the result:

```text
feasible 0.5.4 · rout.mps.gz
  MIP  291 rows · 556 columns (300 binary, 15 integer) · 2,431 non-zeros

       time        nodes       open  its/node       best solution               bound       gap
r      49ms            1          0         —                   —          982.172857         —
*     254ms        1,404      1,205        77             1168.79          1013.35263    13.30%
*     716ms       13,076     10,419        31             1138.38          1033.02976     9.25%
*     1.42s       30,517      9,767        27             1077.56          1061.84741     1.46%

  ✓ optimal  1077.56
    1.71s · 36,682 nodes · 930,695 simplex iterations
```

Rows marked `*` report a new best solution, `r` the root node after its cutting planes; plain rows are written about once a second. `bound` is the proven bound on the optimum, and `gap` the relative distance between the two.

The table also tells you where a hard model is stuck:

- **the bound stalls while `open` keeps growing**: the relaxation is weak (often penalty or slack variables in the objective, or big-M constraints); a tighter formulation helps most.
- **`best solution` stays empty or far from the bound**: finding solutions is the problem; a known solution passed as a MIP start (`Options::mip_start`) gives the search a head start.
- **`its/node` is high**: node LPs are expensive; fewer threads per LP or a smaller model (more presolve, fewer redundant rows) helps throughput.

Press **Ctrl-C** to stop: the solve ends at once and reports the best solution found so far (status `interrupted`). A second Ctrl-C exits immediately.

`--output FILE` writes the solution as `name value` lines (with the status and objective as `#` comments), and `--print-solution` prints its non-zero values. `--start FILE` reads such a file (or any `name value` lines, e.g. a solution from another solver) as a MIP start: the search begins with it as the incumbent, which prunes from the first node on and lets a re-solve after a small model change start where the last one ended.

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

`status` is one of `optimal`, `infeasible`, `unbounded`, `time_limit`, `iteration_limit`, `node_limit`, `interrupted` or `error` (followed by a `message:` line). `--check` adds the largest bound, row and dual violations of the solution measured on the original model, and the certified bound for LPs. `--sensitivity` adds LP objective and RHS stability intervals, `--pool-limit N` collects up to `N` distinct feasible MIP solutions, and `--exact` solves LPs or MIPs in exact rational arithmetic (`objective_exact:`).

The exit status is 0 whenever the solver finished, whatever the status, 1 on a read or solver error, and 2 on invalid arguments.

## Inspecting, verifying, and converting

`feasible info FILE` prints the size and structure of a model: problem class (`LP`, `QP`, `QCP`, `MIP`, `MIQP`, `MIQCP`), row types, quadratic/indicator/SOS counts, and the ranges of the matrix, cost, bound and right-hand-side coefficients (widely spread ranges hint at numerical trouble).

`feasible verify CERT.vipr` independently checks a VIPR 1.0 proof certificate in exact rational arithmetic (when built with `--features exact`).

`feasible convert IN OUT` rewrites a model in the format given by the output file's extension (`.lp` or `.mps`); the input may be compressed.

## MCP server

`feasible mcp` runs a built-in JSON-RPC 2.0 MCP server over stdio. Every tool takes a model as text in `model` or as a file in `path`:

| Tool | Toolset | What it does |
|---|---|---|
| `solve_model` | solve | Solve an LP, QP, conic or MIP model |
| `analyze_sensitivity` | solve | Objective and right-hand-side ranges of an LP |
| `inspect_model` | diagnose | Size and structure without solving |
| `explain_infeasibility` | diagnose | A minimal conflicting set of constraints and bounds (IIS) |
| `convert_model` | convert | Return the model as LP, MPS or fixed MPS text |
| `write_model` | convert | Write the model to a file (the only tool that writes) |
| `verify_certificate` | verify | Check a VIPR 1.0 certificate (needs the `exact` feature) |

`--read-only` hides `write_model`, and `--toolsets solve,diagnose` shows only the groups named. Arguments that a tool does not declare are refused before anything is read, and long results are cut to 500 entries per map with a `truncated` note.

```json
{
  "mcpServers": {
    "feasible": {
      "command": "feasible",
      "args": ["mcp", "--read-only"]
    }
  }
}
```

Add that entry to your MCP client's configuration to let an AI agent build, solve and inspect models.

## Options

```text
{{#include cli-help.txt}}
```
