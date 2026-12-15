# Contributing

```sh
git config core.hooksPath .githooks   # once per clone: enable the git hooks
cargo test --release                  # the full test suite (use release mode)
cargo test --release --no-default-features
```

The hooks run the same commands as CI: `cargo fmt --check` and
[typos](https://github.com/crate-ci/typos) (if installed) before each commit,
and `cargo clippy -- -D warnings` before each push. CI
(`.github/workflows/ci.yml`, Linux) runs lint, spelling, the tests, cargo-deny
(licenses, bans, sources), the MSRV build (Rust 1.88) and every Netlib LP
against its published optimum on every push and pull request; advisories are
checked weekly, and the larger benchmark sets run on manual dispatch.

For a quick check of `src/presolve/mod.rs` and postsolve reconstruction, run
`python3 -I tools/verify.py presolve --suite smoke`. It builds the release CLI
and solves three LPs with presolve on and off, using one thread. No benchmark
download is needed. Use `--case afiro` for Netlib, `--case singleton` for a
unique known assignment, or `--case infeasible` for contradictory bounds.
`--seed 1842` reproduces the default generated inputs and simplex seed.
Each run replaces the selected cases’ reports, models, commands, logs and
JSON results under `target/verification/presolve/<case>/`.
