#!/usr/bin/env bash

# Run comfy-gate natively without Docker.
# The gate reads only the process environment, so .env is exported first.
# Usage: scripts/run-local.sh

set -euo pipefail
cd "$(dirname "$0")/.."
[[ -f .env ]] || { echo "missing .env: cp .env.example .env" >&2; exit 1; }
python=python3
[[ -x .venv/bin/python ]] && python=.venv/bin/python
set -a
source .env
set +a
exec "$python" -m gate
