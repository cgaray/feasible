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
