#!/usr/bin/env python
"""Execution-based code benchmarking (v5): HumanEvalPlus-TR (164 tasks; base assertions + EvalPlus extra inputs checked against the canonical solution).
Reports pass@1, Syntax Error Rate (SER), name-error, assertion-failure, runtime-error and timeout rates. Greedy decoding.
Resumable: generations cached in results/generations/.

Afterwards (or alone with --stats-only) the paired significance tests on pass@1 are written to results/significance.csv:
paired bootstrap 95% CI of the difference (10k resamples over tasks, seed 0) + exact two-sided McNemar test."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(__file__))
from eval_lib import *
import numpy as np, pandas as pd
from math import comb

PAIRS = [("M2n", "M2"), ("M2n", "B1"), ("M2n", "B2"), ("M2", "B1"), ("M2", "B2"), ("B1", "B2"),
         ("M2n", "M1"), ("M2", "M1"), ("M1", "B1"), ("M1", "B2")]
GENERATIONS = RESULTS / "generations"


def evaluate(labels, bs, out_name):
    from gen_utils import load, generate, free
    HE = humanevalplus_tr(); GENERATIONS.mkdir(exist_ok=True)
    for lab in labels:
        name, path = MODELS[lab]; hf = GENERATIONS / f"{lab}_humanevalplus.json"
        if not hf.exists():
            tok, model = load(path)
            out = generate(tok, model, humaneval_prompts(HE), 384, bs, HE_STOPS, f"{lab}:humanevalplus")
            json.dump(out, open(hf, "w"), ensure_ascii=False); free(model)
        he = json.load(open(hf))
        res = run_many(humanevalplus_programs(HE, he)); row = dict(label=lab, model=name, **{f"he_{k}": v for k, v in rates([s for s, _ in res]).items()})
        pd.DataFrame([dict(task_id=p["task_id"], status=s, detail=d) for p, (s, d) in zip(HE, res)]).to_csv(GENERATIONS / f"{lab}_humanevalplus_status.csv", index=False)
        print(row, flush=True)
        table = RESULTS / out_name; prev = pd.read_csv(table) if table.exists() else pd.DataFrame()
        pd.concat([prev[prev.label != lab] if len(prev) else prev, pd.DataFrame([row])]).to_csv(table, index=False)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def significance():
    files = {l: GENERATIONS / f"{l}_humanevalplus_status.csv" for l in MODELS}
    missing = [l for l, f in files.items() if not f.exists()]
    if missing:
        print("significance tests skipped, not evaluated yet:", ", ".join(missing)); return
    S = {l: (pd.read_csv(f).sort_values("task_id").status == "passed").values.astype(int) for l, f in files.items()}
    rng = np.random.default_rng(0); n = len(next(iter(S.values()))); idx = rng.integers(0, n, (10000, n)); rows = []
    for a, b in PAIRS:
        d = S[a] - S[b]; boot = d[idx].mean(1) * 100; lo, hi = np.percentile(boot, [2.5, 97.5])
        x, y = int(((S[a] == 1) & (S[b] == 0)).sum()), int(((S[a] == 0) & (S[b] == 1)).sum())
        rows.append(dict(a=a, b=b, pass_a=100 * S[a].mean(), pass_b=100 * S[b].mean(), diff=100 * d.mean(), ci_lo=lo, ci_hi=hi, a_only=x, b_only=y, mcnemar_p=mcnemar_exact(x, y)))
    df = pd.DataFrame(rows); df.to_csv(RESULTS / "significance.csv", index=False); print(df.round(3).to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default=",".join(MODELS)); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", default="code_results.csv"); ap.add_argument("--stats-only", action="store_true", help="only recompute the significance tests")
    a = ap.parse_args()
    if not a.stats_only:
        evaluate(a.models.split(","), a.bs, a.out)
    significance()


if __name__ == "__main__":
    main()
