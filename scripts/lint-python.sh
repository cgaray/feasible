#!/bin/sh
set -eu
pin=$(cat scripts/ruff.txt)
set -- check --config ruff.toml --ignore-noqa .
if command -v ruff >/dev/null 2>&1 && [ "$(ruff --version)" = "ruff ${pin#ruff==}" ]; then
    exec ruff "$@"
elif command -v uvx >/dev/null 2>&1; then
    exec uvx --from "$pin" ruff "$@"
fi
echo "Install uv or run python3 -m pip install -r scripts/ruff.txt" >&2
exit 1
