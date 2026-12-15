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
