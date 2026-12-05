#!/usr/bin/env bash
# MergeKit runner: builds merged_models/<name> from configs/<name>.yml (M2: evo, M2n: evo_n, the CMA-ES champion recipes). Skips finished merges.
# Runs from the project root, because the recipes refer to theta_TR by the relative path merged_models/zero9_tr.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"; source env.sh
MERGE="$ROOT/.venv/bin/mergekit-yaml"; [ -x "$MERGE" ] || MERGE=mergekit-yaml   # no .venv (e.g. Colab): use PATH
for name in "$@"; do
  out="$ROOT/merged_models/$(echo $name | sed 's/^linear$/linear/')"
  [ "$name" = evo ] && [ ! -f "$ROOT/configs/evo.yml" ] && { echo "[skip] evo: configs/evo.yml missing"; continue; }
  if [ -f "$out/model.safetensors.index.json" ] || [ -f "$out/model.safetensors" ]; then echo "[skip] $name"; continue; fi
  echo "[merge] $name"
  "$MERGE" "$ROOT/configs/$name.yml" "$out" --cuda --copy-tokenizer --lazy-unpickle --random-seed 0 \
      > "$ROOT/logs/merge_$name.log" 2>&1 || echo "[FAIL] $name"
done
