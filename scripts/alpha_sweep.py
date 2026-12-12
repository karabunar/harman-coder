#!/usr/bin/env python
"""Single-coefficient baseline for the block-wise search: theta = theta_code + alpha * (theta_TR - theta_code), same alpha for every tensor
(alpha = 0 -> B1, alpha = 1 -> B2).

Same selection protocol as M2n, so the two are comparable: every alpha of the grid is scored with the CMA-ES fitness on the search validation split
(MBPP-TR + MLSUM-TR, items 0..49), the top 3 are re-validated on the fresh split (items 50..89) and only the winner is evaluated on
HumanEvalPlus-TR. The test set plays no part in choosing alpha.

Outputs: results/alpha_sweep.csv, alpha_best.json, generations/U_humanevalplus*.{json,csv}, alpha_significance.csv. Resumable."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import torch, numpy as np, pandas as pd


def blend_(model, code, tr, alpha):
    """Set every parameter of model to theta_code + alpha * (theta_TR - theta_code), in place."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(torch.lerp(code[name].float(), tr[name].float(), float(alpha)))


def top_k(rows, k):
    return sorted(rows, key=lambda r: r["fitness"], reverse=True)[:k]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--alphas", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    ap.add_argument("--nval", type=int, default=50)
    ap.add_argument("--nfresh", type=int, default=40)
    a = ap.parse_args()

    from evo_lib import _state_dict
    from evo_search import candidate_fitness
    from eval_lib import (mbpp_tr_val, mlsum, humanevalplus_tr, humaneval_prompts, humanevalplus_programs, run_many, rates, HE_STOPS)
    from gen_utils import load, generate
    from evaluate_code import mcnemar_exact

    tr, code = _state_dict(str(TR_DIR)), _state_dict(CODE_ID)
    tok, model = load(str(TR_DIR))

    def score(alpha, tasks, items):
        blend_(model, code, tr, alpha)
        F, m = candidate_fitness(tok, model, tasks, items)
        row = dict(alpha=alpha, fitness=F, **m)
        print(row, flush=True)
        return row

    sweep_path = RESULTS / "alpha_sweep.csv"
    rows = pd.read_csv(sweep_path).to_dict("records") if sweep_path.exists() else []
    tasks, items = mbpp_tr_val(a.nval, 0), mlsum("validation", a.nval, 0)
    for alpha in (float(x) for x in a.alphas.split(",")):
        if not any(np.isclose(r["alpha"], alpha) for r in rows):
            rows.append(score(alpha, tasks, items))
            pd.DataFrame(rows).to_csv(sweep_path, index=False)

    tasks, items = mbpp_tr_val(a.nfresh, a.nval), mlsum("validation", a.nfresh, a.nval)
    fresh = [score(r["alpha"], tasks, items) for r in top_k(rows, 3)]
    best = top_k(fresh, 1)[0]["alpha"]
    with open(RESULTS / "alpha_best.json", "w") as f:
        json.dump(dict(alpha=best, revalidation=fresh, nval=a.nval, nfresh=a.nfresh), f, indent=1)

    # test set: the selected alpha only, decoded as in evaluate_code.py
    gen_dir = RESULTS / "generations"
    HE = humanevalplus_tr()
    blend_(model, code, tr, best)
    out = generate(tok, model, humaneval_prompts(HE), 384, 16, HE_STOPS, f"U(alpha={best}):humanevalplus")
    with open(gen_dir / "U_humanevalplus.json", "w") as f:
        json.dump(out, f, ensure_ascii=False)
    res = run_many(humanevalplus_programs(HE, out))
    status = pd.DataFrame([dict(task_id=p["task_id"], status=s, detail=d) for p, (s, d) in zip(HE, res)])
    status.to_csv(gen_dir / "U_humanevalplus_status.csv", index=False)
    print("U", best, rates([s for s, _ in res]))

    passed = lambda df: (df.sort_values("task_id").status == "passed").values.astype(int)
    u = passed(status)
    idx = np.random.default_rng(0).integers(0, len(u), (10000, len(u)))
    tests = []
    for lab in ("M2n", "M2", "B1"):
        o = passed(pd.read_csv(gen_dir / f"{lab}_humanevalplus_status.csv"))
        d = o - u
        lo, hi = np.percentile(d[idx].mean(1) * 100, [2.5, 97.5])
        x, y = int(((o == 1) & (u == 0)).sum()), int(((o == 0) & (u == 1)).sum())
        tests.append(dict(a=lab, b="U", alpha=best, pass_a=100 * o.mean(), pass_b=100 * u.mean(), diff=100 * d.mean(),
                          ci_lo=lo, ci_hi=hi, a_only=x, b_only=y, mcnemar_p=mcnemar_exact(x, y)))
    df = pd.DataFrame(tests)
    df.to_csv(RESULTS / "alpha_significance.csv", index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
