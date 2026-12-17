#!/usr/bin/env bash
# Portable terminal runner. --analysis-only never enters model/GPU preparation.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source env.sh
PY="${PYTHON:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY=python
exec "$PY" scripts/language_pipeline.py "$@"
