#!/usr/bin/env bash
# Usage: scripts/ship.sh "commit message" path [path ...]
# Formats and lints, runs the hooks twice (the first run may fix files), runs the tests,
# then commits and pushes the given paths. Stops with the failing output if anything fails.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo 'usage: scripts/ship.sh "message" path [path ...]'
  exit 2
fi
message="$1"
shift

uv run ruff format src tests app
uv run ruff check --fix src tests app
uv run pre-commit run --all-files > /dev/null 2>&1 || true
out=$(uv run pre-commit run --all-files 2>&1) || { echo "$out"; exit 1; }
uv run pytest -q
git add "$@"
git commit -q -m "$message"
git push -q
git log --oneline -1
