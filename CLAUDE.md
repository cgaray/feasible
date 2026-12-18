# CLAUDE.md

A pure-Rust LP, QP, conic and mixed-integer solver, published to crates.io and PyPI. `CONTRIBUTING.md` has the rules for performance changes and for AI-written changes; they apply to you.

## Checks

```sh
git config core.hooksPath .githooks        # once per clone; the hooks are off until you do
cargo nextest run --release                # the test suite, as CI runs it (or: cargo test --release)
sh scripts/check-rust.sh                   # what pre-push and CI's lint job run
python3 -I tools/verify.py presolve --suite smoke   # quick check after touching presolve or postsolve
```

A change is done when the first three pass and a test fails on the code before the change. CI also checks things a local run won't show you:

- The library has to build for `wasm32-unknown-unknown` and with `--no-default-features`.
- The default build's direct dependencies are an allow-list in the `minimal-deps` job of `.github/workflows/ci.yml`. A new one fails CI, so put it behind a feature or raise it with the user.
- The MSRV in `Cargo.toml`, licenses (`deny.toml`), the TLA+ specs in `specs/`, and correct statuses on the Netlib feasible and infeasible sets.

## What matters here

- A wrong answer is the worst outcome: a wrong status (optimal, infeasible, unbounded) or a wrong objective. No speedup justifies one. When a change touches tolerances, scaling, presolve or pruning in the search, test it against a case where the true answer is known.
- `unsafe` is forbidden in the library and CLI, and there is no C or FFI. That is a published claim in the README.
- fluxome and other crates depend on the released API, so say so when a change breaks it.

## Releases

`main` takes changes only through a pull request with the required checks green. Publishing a GitHub release for a `v*` tag publishes to crates.io and PyPI, and a published version can't be replaced. Prepare the version bump and the notes, then leave the tag and the release to the user unless they ask for them.
