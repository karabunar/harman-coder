#!/usr/bin/env python
"""Sparsified-delta baselines: theta = theta_code + alpha * S(theta_TR - theta_code) in every transformer-layer tensor (non-layer tensors: plain
alpha blend, their delta is ~0). S is one of
  trim : TIES trim step, keep the `density` fraction of entries of largest magnitude per tensor (with a single task vector relative to B1 there
         is no sign election left, so this is the TIES-style baseline);
  dare : DARE, drop each entry with probability 1 - density and rescale the kept ones by 1/density (fixed seed).

Same selection protocol as alpha_sweep.py / M2n: grid scored with the CMA-ES fitness on validation items 0..49, top 3 re-validated on 50..89,
only the winner evaluated on HumanEvalPlus-TR. Outputs: results/delta_methods_sweep.csv, delta_methods_best.json, delta_methods_significance.csv,
generations/DM_humanevalplus*. Resumable."""
import sys, os, json, argparse, itertools
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import torch, numpy as np, pandas as pd

LAYER_PREFIX = "model.layers."


def sparsify(delta, method, density, gen=None):
    """Sparsified copy of delta (any shape). density = 1 returns delta unchanged."""
    if density >= 1:
        return delta
    if method == "trim":
        k = max(1, int(round(density * delta.numel())))
        mask = torch.zeros(delta.numel(), dtype=torch.bool, device=delta.device)
        mask[delta.abs().flatten().topk(k).indices] = True      # exact k, also when magnitudes tie (bf16 differences do)
        return torch.where(mask.view_as(delta), delta, torch.zeros_like(delta))
    if method == "dare":
        keep = torch.rand(delta.shape, generator=gen, device=delta.device) < density
        return torch.where(keep, delta / density, torch.zeros_like(delta))
    raise ValueError(method)


def merge_(model, code, tr, method, density, alpha, seed=0):
    """In place: theta = theta_code + alpha * sparsify(theta_TR - theta_code) on the layer tensors, plain blend elsewhere."""
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            c, t = code[name].to(dev).float(), tr[name].to(dev).float()
            d = t - c
            if name.startswith(LAYER_PREFIX):
                d = sparsify(d, method, density, gen)
            p.copy_(c + alpha * d)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--methods", default="trim,dare")
    ap.add_argument("--densities", default="0.3,0.6")
    ap.add_argument("--alphas", default="0.4,0.7,1.0")
    ap.add_argument("--nval", type=int, default=50)
    ap.add_argument("--nfresh", type=int, default=40)
    a = ap.parse_args()

    from evo_lib import _state_dict
    from evo_search import candidate_fitness
    from alpha_sweep import top_k
    from eval_lib import (mbpp_tr_val, mlsum, humanevalplus_tr, humaneval_prompts, humanevalplus_programs, run_many, rates, HE_STOPS)
    from gen_utils import load, generate
    from evaluate_code import mcnemar_exact

    tr, code = _state_dict(str(TR_DIR)), _state_dict(CODE_ID)
    tok, model = load(str(TR_DIR))

    def score(cfg, tasks, items):
        merge_(model, code, tr, cfg["method"], cfg["density"], cfg["alpha"])
        F, m = candidate_fitness(tok, model, tasks, items)
        row = dict(**cfg, fitness=F, **m)
        print(row, flush=True)
        return row

    same = lambda r, c: r["method"] == c["method"] and np.isclose(r["density"], c["density"]) and np.isclose(r["alpha"], c["alpha"])
    sweep_path = RESULTS / "delta_methods_sweep.csv"
    rows = pd.read_csv(sweep_path).to_dict("records") if sweep_path.exists() else []
    tasks, items = mbpp_tr_val(a.nval, 0), mlsum("validation", a.nval, 0)
    grid = [dict(method=m, density=float(d), alpha=float(al)) for m, d, al in
            itertools.product(a.methods.split(","), a.densities.split(","), a.alphas.split(","))]
    for cfg in grid:
        if not any(same(r, cfg) for r in rows):
            rows.append(score(cfg, tasks, items))
            pd.DataFrame(rows).to_csv(sweep_path, index=False)

    tasks, items = mbpp_tr_val(a.nfresh, a.nval), mlsum("validation", a.nfresh, a.nval)
    fresh = [score({k: r[k] for k in ("method", "density", "alpha")}, tasks, items) for r in top_k(rows, 3)]
    best = top_k(fresh, 1)[0]
    cfg = {k: best[k] for k in ("method", "density", "alpha")}
    with open(RESULTS / "delta_methods_best.json", "w") as f:
        json.dump(dict(best=cfg, revalidation=fresh, nval=a.nval, nfresh=a.nfresh), f, indent=1)

    gen_dir = RESULTS / "generations"
    HE = humanevalplus_tr()
    merge_(model, code, tr, **cfg)
    out = generate(tok, model, humaneval_prompts(HE), 384, 16, HE_STOPS, f"DM{cfg}:humanevalplus")
    with open(gen_dir / "DM_humanevalplus.json", "w") as f:
        json.dump(out, f, ensure_ascii=False)
    res = run_many(humanevalplus_programs(HE, out))
    status = pd.DataFrame([dict(task_id=p["task_id"], status=s, detail=d) for p, (s, d) in zip(HE, res)])
    status.to_csv(gen_dir / "DM_humanevalplus_status.csv", index=False)
    print("DM", cfg, rates([s for s, _ in res]))

    passed = lambda df: (df.sort_values("task_id").status == "passed").values.astype(int)
    u = passed(status)
    idx = np.random.default_rng(0).integers(0, len(u), (10000, len(u)))
    tests = []
    for lab in ("M2n", "M2", "B1"):
        o = passed(pd.read_csv(gen_dir / f"{lab}_humanevalplus_status.csv"))
        d = o - u
        lo, hi = np.percentile(d[idx].mean(1) * 100, [2.5, 97.5])
        x, y = int(((o == 1) & (u == 0)).sum()), int(((o == 0) & (u == 1)).sum())
        tests.append(dict(a=lab, b="DM", **cfg, pass_a=100 * o.mean(), pass_b=100 * u.mean(), diff=100 * d.mean(),
                          ci_lo=lo, ci_hi=hi, a_only=x, b_only=y, mcnemar_p=mcnemar_exact(x, y)))
    df = pd.DataFrame(tests)
    df.to_csv(RESULTS / "delta_methods_significance.csv", index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
