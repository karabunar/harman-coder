#!/usr/bin/env bash
# Full pipeline after the evolutionary search. Usage: bash scripts/run_pipeline.sh   (re-runnable; finished steps are skipped)
#   1 CMA-ES 6-block search   2 build champion M2 (MergeKit) + verify   3 HumanEvalPlus-TR eval of all models   4 SCR-vs-w*
# M1: bash scripts/run_merges.sh slerp, then evaluate_code.py --models M1. Not in this repository: the 6-block merge function (scripts/block_merge.py here is only its interface),
# MLSUM-TR evaluation, GPU/throughput profiling, convergence and Pareto analysis.
set -euo pipefail   # stop at the first failing step: the DONE marker below is only written after every step succeeded
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"; source env.sh; PY="$ROOT/.venv/bin/python"; [ -x "$PY" ] || PY=python; L=logs
[ -f results/evo_best.json ] || $PY scripts/evo_search.py search --gens 10 --pop 8 --nval 15 --seed 161090 >> $L/evo_search.log 2>&1
bash scripts/run_merges.sh evo > $L/merge_evo_run.log 2>&1
$PY scripts/evo_search.py verify > $L/verify_evo.log 2>&1
$PY scripts/evaluate_code.py > $L/evaluate_code.log 2>&1
[ -f results/scr_analysis.csv ] || $PY scripts/weight_analysis.py scr > $L/diagnose_scr.log 2>&1
$PY scripts/weight_analysis.py corr > $L/correlate_scr_evo.log 2>&1
echo done > $L/PIPELINE_DONE
