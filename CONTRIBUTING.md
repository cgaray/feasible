# Contributing

```sh
git config core.hooksPath .githooks   # once per clone: enable the git hooks
cargo test --release                  # the full test suite (use release mode)
cargo test --release --no-default-features
```

Pre-commit checks Rust formatting and spelling (when `typos` is installed).
For Python changes, it runs `sh scripts/lint-python.sh` with the same pinned
Ruff as CI. Install `uv` or run `python3 -m pip install -r scripts/ruff.txt`.

Pre-push and CI run `sh scripts/check-rust.sh` for all-feature Clippy,
compilation and release CLI/MCP tests with `--no-default-features`. CI also requires
the architecture check. To enable it locally, run
`rustup component add rust-analyzer rust-src` and
`cargo install --locked deslop-please --version '=0.1.4'`.

The Linux CI workflow checks code changes for licensing, MSRV compatibility
and correctness on the Netlib feasible and infeasible sets. Advisories run
weekly. The larger benchmarks run on manual dispatch.

For a quick check of `src/presolve/mod.rs` and postsolve reconstruction, run
`python3 -I tools/verify.py presolve --suite smoke`. It builds the release CLI
and solves three LPs with presolve on and off, using one thread. No benchmark
download is needed. Use `--case afiro` for Netlib, `--case singleton` for a
unique known assignment, or `--case infeasible` for contradictory bounds.
`--seed 1842` reproduces the default generated inputs and simplex seed.
Each run replaces the selected cases’ reports, models, commands, logs and
JSON results under `target/verification/presolve/<case>/`.

## Performance changes

Decide how a change will be judged before tuning it: the benchmark sets, the
metric (solved count, wrong answers, shifted geometric mean), the time limit
and the number of seeds. Tune on the `lp`, `qp` and `mip` sets. Do not tune on
`mip-holdout`; report it alongside the tuning sets so that a gain that only
fits the tuning instances shows up. Report each set separately, with any
instance that got slower or now fails, and use `--seeds K` when the change
affects the parallel search. A change that adds a wrong answer is not accepted
for any speedup.

## Changes written with AI tools

You are responsible for every line you submit, whoever or whatever wrote it.
Before opening a pull request:

- Make sure the tests check the behavior the change claims, not only that the
  code runs. A test should fail on the code before the change.
- Check every new dependency on crates.io or PyPI: that it exists, is the
  crate you meant, and is maintained. Default builds take only the vetted
  dependencies in `Cargo.toml`.
- Check every paper, algorithm and citation against the original source.
  Generated references can be wrong or made up.
- Be ready to explain the change and its numerical choices (tolerances,
  thresholds, defaults) in review.

If an existing module can take the change, extend it rather than adding a
parallel one.
