#!/bin/sh
set -eu
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo check --no-default-features --locked --all-targets
cargo test --no-default-features --locked --release --test cli --test mcp

if command -v deslop-please >/dev/null 2>&1 || [ -n "${GITHUB_ACTIONS:-}" ]; then
    deslop-please --all-features
fi
