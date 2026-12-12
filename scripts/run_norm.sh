#!/usr/bin/env bash
# M2n: norm-balanced E-Merge. warp w^0.396 (0.5 -> 0.76 equal-norm point) + non-layer tensors pinned; 50+50 val search, top-3 fresh revalidation, merge, verify, HumanEvalPlus-TR, SCR-vs-w*.
set -euo pipefail   # stop at the first failing step: the DONE marker below is only written after every step succeeded
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"; source env.sh; PY="$ROOT/.venv/bin/python"; [ -x "$PY" ] || PY=python; L=logs
[ -f results/evo_log_n.csv ] && [ "$(grep -c . results/evo_log_n.csv)" -gt 80 ] || $PY scripts/evo_search.py search --gens 10 --pop 8 --nval 50 --seed 297898 --tag n --warp >> $L/evo_search_n.log 2>&1
{ [ -f results/evo_best_n.json ] && grep -q revalidation results/evo_best_n.json; } || $PY scripts/evo_search.py rerank --tag n --warp > $L/rerank_n.log 2>&1
bash scripts/run_merges.sh evo_n > $L/merge_evo_n_run.log 2>&1
$PY scripts/evo_search.py verify --tag n --warp --model evo_n > $L/verify_evo_n.log 2>&1
$PY scripts/evaluate_code.py --models M2n > $L/evaluate_code_n.log 2>&1
$PY scripts/weight_analysis.py corr --tag n > $L/correlate_scr_evo_n.log 2>&1
echo done > $L/NORM_DONE
