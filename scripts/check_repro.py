#!/usr/bin/env python
"""Two checks behind claims of the README, CPU only:

seeds     replay CMA-ES with the effective seeds of results/search_seeds.json and the logged fitness values; every candidate of every
          generation must equal the one in the search log (to the 5 decimals stored there).
harness   HumanEvalPlus-TR harness: all canonical solutions must pass and a constant `return None` must pass none.

Usage: python scripts/check_repro.py [seeds] [harness]   (default: both). Exits with an error if a check fails."""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import numpy as np, pandas as pd


def seeds():
    import cma
    with open(RESULTS / "search_seeds.json") as f:
        runs = json.load(f)
    for name, r in runs.items():
        log = pd.read_csv(ROOT / r["search_log"])
        es = cma.CMAEvolutionStrategy(N_BLOCKS * [0.5], r["sigma0"], dict(bounds=[0, 1], popsize=r["popsize"], seed=r["effective_seed"], verbose=-9))
        worst = 0.0
        for g in range(1, r["generations"] + 1):
            X = es.ask()
            gen = log[log.gen == g].sort_values("idx")
            worst = max(worst, float(np.abs(np.array(X) - np.array([json.loads(w) for w in gen.w])).max()))
            es.tell(X, list(-gen.fitness.values))
        print(f"{name}: seed {r['effective_seed']}, {r['generations'] * r['popsize']} candidates, max |replayed - logged| = {worst:.1e}")
        assert worst < 1e-5, f"{name}: the replay does not reproduce the search log"


def harness():
    from eval_lib import humanevalplus_tr, humanevalplus_programs, run_many
    HE = humanevalplus_tr()
    count = lambda completions: sum(s == "passed" for s, _ in run_many(humanevalplus_programs(HE, completions)))
    canonical, constant = count([t["canonical_solution"] for t in HE]), count(["    return None\n"] * len(HE))
    print(f"canonical solutions: {canonical}/{len(HE)} pass; constant `return None`: {constant}/{len(HE)}")
    assert canonical == len(HE) and constant == 0, "harness check failed"


if __name__ == "__main__":
    checks = dict(seeds=seeds, harness=harness)
    for name in sys.argv[1:] or checks:
        checks[name]()
