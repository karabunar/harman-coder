#!/usr/bin/env python
"""CMA-ES search for the block-wise merge weights w in [0,1]^6 (6 blocks x 6 layers). Subcommands:

search   run the search. Validation: MBPP-TR (first --nval train tasks, execution-based) + MLSUM-TR validation split (first --nval articles).
         The test sets (HumanEvalPlus-TR, MLSUM-TR test) are never touched. Generation 0 evaluates the uniform w = 0.5 reference. The search
         state is pickled after every generation, so an interrupted run resumes where it stopped.
         Outputs (suffix _<tag> when --tag is given): results/evo_log.csv, evo_best.json, evo_state.pkl, configs/evo.yml.
rerank   guard against selection bias: re-evaluate the top-k candidates of a finished search on a FRESH validation split (default: tasks and
         articles 50..89, disjoint from the search validation and from every test set) and keep the best.
         Writes results/evo_best_<tag>.json (champion + the re-validation table) and configs/evo_<tag>.yml.
verify   check that the MergeKit-built champion equals the in-process block-wise lerp that CMA-ES optimised (relative error per tensor; the
         expected max error is bf16 rounding, ~5e-3).   M2: verify      M2n: verify --tag n --warp --model evo_n

rescore  score the built model with the search fitness and compare with the logged value of the champion (results/evo_rescore[_n].json).
         M2: rescore      M2n: rescore --tag n --model evo_n --nval 50

Fitness (maximised, all terms in %):  F = GAMMA * pass@1 + (1 - GAMMA) * chrF++ - DELTA * SER
pass@1 / SER come from executing the model's MBPP-TR solutions, chrF++ from its MLSUM-TR validation summaries.
--warp uses the norm-balanced parametrisation (see evo_lib.eff_weight)."""
import sys, os, json, time, argparse, pickle
sys.path.insert(0, os.path.dirname(__file__))
from evo_lib import *
from evo_lib import _state_dict
import cma, numpy as np, pandas as pd
from eval_lib import *
from gen_utils import load, generate
from block_merge import LayerMerger

GAMMA, DELTA = 0.6, 0.2


def candidate_fitness(tok, model, mbpp_tasks, mlsum_items):
    completions = generate(tok, model, mbpp_prompts(mbpp_tasks), 256, bs=20, stop_strings=CODE_STOPS, progress=False)
    code = rates([status for status, _ in run_many(mbpp_programs(mbpp_tasks, completions))])
    summaries = generate(tok, model, [t["prompt"] for t in mlsum_items], 80, bs=20, stop_strings=["###"], progress=False)
    chrf = chrfpp([clean_text(s) for s in summaries], [t["reference"] for t in mlsum_items])
    F = GAMMA * code["pass_at_1"] + (1 - GAMMA) * chrf - DELTA * code["syntax_error_pct"]
    return F, dict(pass1_val=code["pass_at_1"], chrf_val=chrf, ser_val=code["syntax_error_pct"])


def evaluator(n, start, warp):
    """Load theta_TR once and return w -> (fitness, metrics) on the validation items start .. start+n-1."""
    mbpp_tasks, mlsum_items = mbpp_tr_val(n, start), mlsum("validation", n, start)
    tok, model = load(str(TR_DIR))
    merger = LayerMerger(model, warp=warp)

    def fitness(w):
        merger.apply(w)
        return candidate_fitness(tok, model, mbpp_tasks, mlsum_items)

    return fitness


def search(a):
    suffix = f"_{a.tag}" if a.tag else ""
    fitness = evaluator(a.nval, 0, a.warp)

    state_path, log_path = RESULTS / f"evo_state{suffix}.pkl", RESULTS / f"evo_log{suffix}.csv"
    if state_path.exists():
        with open(state_path, "rb") as f:
            es, rows = pickle.load(f)
    else:
        es = cma.CMAEvolutionStrategy(N_BLOCKS * [0.5], a.sigma, dict(bounds=[0, 1], popsize=a.pop, seed=a.seed, verbose=-9))
        F0, m0 = fitness(np.full(N_BLOCKS, 0.5))          # generation 0: uniform reference
        rows = [dict(gen=0, idx=-1, fitness=F0, **m0, w=json.dumps([0.5] * N_BLOCKS))]
        print("uniform(0.5) val:", F0, m0, flush=True)

    done = len({r["gen"] for r in rows if r["gen"] > 0})
    for g in range(done + 1, a.gens + 1):
        t0 = time.time()
        X = es.ask()
        scores = []
        for i, x in enumerate(X):
            F, m = fitness(x)
            scores.append(F)
            rows.append(dict(gen=g, idx=i, fitness=F, **m, w=json.dumps([round(float(v), 5) for v in x])))
            print(f"gen {g} cand {i}: F={F:.2f} pass1={m['pass1_val']:.1f} chrF={m['chrf_val']:.1f} SER={m['ser_val']:.1f}", flush=True)
        es.tell(X, [-f for f in scores])                   # cma-es minimises
        with open(state_path, "wb") as f:
            pickle.dump((es, rows), f)
        df = pd.DataFrame(rows)
        df.to_csv(log_path, index=False)
        print(f"== gen {g} done in {time.time()-t0:.0f}s  best-so-far F={df.fitness.max():.2f}", flush=True)

    df = pd.DataFrame(rows)
    best = df.loc[df.fitness.idxmax()]
    w_best = json.loads(best.w)
    meta = dict(w=w_best, fitness=best.fitness, gen=int(best.gen), idx=int(best.idx), gamma=GAMMA, delta=DELTA, popsize=a.pop, sigma0=a.sigma,
                nval=a.nval, seed=a.seed, warp=a.warp, uniform_val_fitness=float(df[df.gen == 0].fitness.iloc[0]))
    with open(RESULTS / f"evo_best{suffix}.json", "w") as f:
        json.dump(meta, f, indent=1)
    write_recipe(w_best, CONFIGS / f"evo{suffix}.yml", warp=a.warp)
    print("champion:", best.gen, best.fitness, w_best)


def rerank(a):
    log = pd.read_csv(RESULTS / f"evo_log_{a.tag}.csv")
    top = log[log.gen > 0].nlargest(a.k, "fitness")
    fitness = evaluator(a.n, a.start, a.warp)

    table = []
    for _, cand in top.iterrows():
        w = json.loads(cand.w)
        F, m = fitness(w)
        table.append(dict(gen=int(cand.gen), idx=int(cand.idx), search_fitness=float(cand.fitness), fresh_fitness=F,
                          fresh_pass1=m["pass1_val"], fresh_chrf=m["chrf_val"], fresh_ser=m["ser_val"], w=w))
        print(table[-1], flush=True)

    best = max(table, key=lambda r: r["fresh_fitness"])
    with open(RESULTS / f"evo_best_{a.tag}.json", "w") as f:
        json.dump(dict(w=best["w"], fresh_fitness=best["fresh_fitness"], revalidation=table, warp=a.warp,
                       fresh_split=dict(mbpp=[a.start, a.start + a.n], mlsum_val=[a.start, a.start + a.n])), f, indent=1)
    write_recipe(best["w"], CONFIGS / f"evo_{a.tag}.yml", warp=a.warp)
    print("champion:", best["w"], best["fresh_fitness"])


def verify(a):
    suffix = f"_{a.tag}" if a.tag else ""
    with open(RESULTS / f"evo_best{suffix}.json") as f:
        per_layer = eff_weight(expand_blocks(json.load(f)["w"]), a.warp)
    w_other = non_layer_weight(per_layer, a.warp)
    merged, tr, code = _state_dict(str(MERGED / a.model)), _state_dict(str(TR_DIR)), _state_dict(CODE_ID)

    errors, non_layer = [], []
    for k, tensor in merged.items():
        m = LAYER_RE.search(k)
        weight = float(per_layer[int(m.group(1))]) if m else w_other
        expected = torch.lerp(tr[k].float(), code[k].float(), weight)
        err = ((tensor.float() - expected).norm() / (expected.norm() + 1e-12)).item()
        errors.append(err)
        if not m:
            non_layer.append((k, round(err, 5)))

    result = dict(n_tensors=len(errors), max_rel_err=max(errors), mean_rel_err=float(np.mean(errors)), non_layer_tensors=non_layer)
    with open(RESULTS / f"evo_recipe_verification{suffix}.json", "w") as f:
        json.dump(result, f, indent=1)
    print(result)


def rescore(a):
    """Score the MergeKit-built model itself with the search fitness and compare with the value logged for the champion during the search.
    Unlike `verify`, this does not rely on the merge formula: it checks that the model that was built behaves like the candidate that was scored."""
    suffix = f"_{a.tag}" if a.tag else ""
    with open(RESULTS / f"evo_best{suffix}.json") as f:
        best = json.load(f)
    log = pd.read_csv(RESULTS / f"evo_log{suffix}.csv")
    logged = log[log.w.map(json.loads).map(lambda w: np.allclose(w, best["w"], atol=1e-5))].iloc[0]
    tok, model = load(str(MERGED / a.model))
    result = dict(model=a.model, search_split=dict(n=a.nval, start=0, logged=dict(fitness=float(logged.fitness), pass1_val=float(logged.pass1_val),
                                                                                chrf_val=float(logged.chrf_val), ser_val=float(logged.ser_val))))
    F, m = candidate_fitness(tok, model, mbpp_tr_val(a.nval, 0), mlsum("validation", a.nval, 0))
    result["search_split"]["built"] = dict(fitness=F, **m)
    if "fresh_split" in best:
        lo, hi = best["fresh_split"]["mbpp"]
        row = next(r for r in best["revalidation"] if np.allclose(r["w"], best["w"]))
        F, m = candidate_fitness(tok, model, mbpp_tr_val(hi - lo, lo), mlsum("validation", hi - lo, lo))
        result["fresh_split"] = dict(n=hi - lo, start=lo, logged=dict(fitness=row["fresh_fitness"], pass1_val=row["fresh_pass1"], chrf_val=row["fresh_chrf"],
                                                                      ser_val=row["fresh_ser"]), built=dict(fitness=F, **m))
    with open(RESULTS / f"evo_rescore{suffix}.json", "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("search")
    s.add_argument("--gens", type=int, default=10)
    s.add_argument("--pop", type=int, default=8)
    s.add_argument("--sigma", type=float, default=0.25)
    s.add_argument("--seed", type=int, default=161090, help="CMA-ES seed (the default reproduces M2; note that cma treats 0 as time-based)")
    s.add_argument("--nval", type=int, default=15, help="number of MBPP-TR tasks and of MLSUM-TR validation articles")
    s.add_argument("--tag", default="")
    s.add_argument("--warp", action="store_true")
    s.set_defaults(run=search)
    r = sub.add_parser("rerank")
    r.add_argument("--tag", default="n")
    r.add_argument("--k", type=int, default=3)
    r.add_argument("--warp", action="store_true")
    r.add_argument("--start", type=int, default=50)
    r.add_argument("--n", type=int, default=40)
    r.set_defaults(run=rerank)
    v = sub.add_parser("verify")
    v.add_argument("--tag", default="")
    v.add_argument("--warp", action="store_true")
    v.add_argument("--model", default="evo")
    v.set_defaults(run=verify)
    c = sub.add_parser("rescore")
    c.add_argument("--tag", default="")
    c.add_argument("--model", default="evo")
    c.add_argument("--nval", type=int, default=15, help="size of the search validation split (M2: 15, M2n: 50)")
    c.set_defaults(run=rescore)
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
