#!/usr/bin/env python
"""External reference point (not a merge): a GGUF model served by llama.cpp, evaluated on HumanEvalPlus-TR and on 250 MLSUM-TR test articles with the
prompts, greedy decoding, stop strings, token limits and scoring code used for the merged models. Recorded run: Bilge-9B-base, Q5_K_M.

Usage: python scripts/external_reference.py --gguf <model.gguf> --llama-server <path to llama-server> [--tag bilge9b_Q5_K_M]
The script starts and stops its own llama-server. Generations are cached in results/external/, so a second call only rescores (no GPU, no server).
The MLSUM-TR generations and the server log stay local (.gitignore): redistribution of the article-derived text is not cleared."""
import sys, json, time, argparse, subprocess, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_lib import *                       # benchmarks, stop strings, sandbox, chrF++
from evaluate_code import mcnemar_exact

HERE = RESULTS / "external"
PORT = 8089


def serve(server, gguf, log):
    proc = subprocess.Popen([str(server), "-m", str(gguf), "-ngl", "99", "-c", "4096", "-np", "1",
                             "--host", "127.0.0.1", "--port", str(PORT)], stdout=open(log, "w"), stderr=subprocess.STDOUT)
    for _ in range(180):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited, see {log}")
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok":
                return proc
        except Exception:
            time.sleep(1)
    proc.terminate(); raise RuntimeError("llama-server did not become ready")


def complete(prompt, n_predict, stops):
    body = dict(prompt=prompt, n_predict=n_predict, stop=stops, temperature=0.0, top_k=1, repeat_penalty=1.0, seed=0, cache_prompt=False)
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    return dict(text=r["content"], tokens=r.get("tokens_predicted"), prompt_tokens=r.get("tokens_evaluated"), truncated=r.get("truncated"))


def generate(prompts, n_predict, stops, cache, desc):
    done = json.load(open(cache)) if cache.exists() else []
    for i in range(len(done), len(prompts)):
        done.append(complete(prompts[i], n_predict, stops))
        if i % 10 == 9 or i == len(prompts) - 1:
            json.dump(done, open(cache, "w"), ensure_ascii=False); print(f"{desc}: {i + 1}/{len(prompts)}", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", help="GGUF file (needed only when generations are missing)"); ap.add_argument("--llama-server", help="llama-server binary")
    ap.add_argument("--tag", default="bilge9b_Q5_K_M", help="prefix of the files in results/external/"); a = ap.parse_args()
    tag = a.tag; HERE.mkdir(exist_ok=True)
    HE, ML = humanevalplus_tr(), mlsum("test", 250)
    he_cache, ml_cache = HERE / f"{tag}_humanevalplus.json", HERE / f"{tag}_mlsum_test.json"
    if not (he_cache.exists() and ml_cache.exists() and len(json.load(open(he_cache))) == len(HE) and len(json.load(open(ml_cache))) == len(ML)):
        if not (a.gguf and a.llama_server):
            ap.error("generations are missing: give --gguf and --llama-server")
        proc = serve(a.llama_server, a.gguf, HERE / f"{tag}_server.log")
        try:
            generate(humaneval_prompts(HE), 384, HE_STOPS, he_cache, "humanevalplus")
            generate([m["prompt"] for m in ML], 80, ["###"], ml_cache, "mlsum")
        finally:
            proc.terminate(); proc.wait(30)
    he, ml = json.load(open(he_cache)), json.load(open(ml_cache))
    assert not any(g["truncated"] for g in he + ml), "a prompt did not fit the context"

    # code: same programs and sandbox as evaluate_code.py
    res = run_many(humanevalplus_programs(HE, [g["text"] for g in he]))
    pd.DataFrame([dict(task_id=t["task_id"], status=s, detail=d) for t, (s, d) in zip(HE, res)]).to_csv(HERE / f"{tag}_humanevalplus_status.csv", index=False)
    out = dict(model=tag, runtime="llama.cpp llama-server, greedy (temperature 0, top_k 1, repeat_penalty 1.0), context 4096, one slot", **{f"he_{k}": v for k, v in rates([s for s, _ in res]).items()})
    S = (pd.read_csv(HERE / f"{tag}_humanevalplus_status.csv").sort_values("task_id").status == "passed").values.astype(int)
    rng = np.random.default_rng(0); idx = rng.integers(0, len(S), (10000, len(S))); rows = []
    for lab in ("B1", "B2", "M1", "M2", "M2n"):
        O = (pd.read_csv(RESULTS / "generations" / f"{lab}_humanevalplus_status.csv").sort_values("task_id").status == "passed").values.astype(int)
        d = S - O; lo, hi = np.percentile(d[idx].mean(1) * 100, [2.5, 97.5]); x, y = int(((S == 1) & (O == 0)).sum()), int(((S == 0) & (O == 1)).sum())
        rows.append(dict(a=tag, b=lab, pass_a=100 * S.mean(), pass_b=100 * O.mean(), diff=100 * d.mean(), ci_lo=lo, ci_hi=hi, a_only=x, b_only=y, mcnemar_p=mcnemar_exact(x, y)))
    pd.DataFrame(rows).to_csv(HERE / f"{tag}_code_significance.csv", index=False)

    # Turkish: same cleaning and corpus chrF++ as the search and the language evaluation; percentile bootstrap over articles (1000 resamples, seed 0)
    hyp, ref = [clean_text(g["text"]) for g in ml], [m["reference"] for m in ML]
    rng = np.random.default_rng(0); boot = []
    for _ in range(1000):
        i = rng.integers(0, len(hyp), len(hyp)); boot.append(chrfpp([hyp[j] for j in i], [ref[j] for j in i]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out.update(n_articles=len(hyp), chrfpp=chrfpp(hyp, ref), chrfpp_ci_lo=lo, chrfpp_ci_hi=hi, mean_prediction_word_count=float(np.mean([len(h.split()) for h in hyp])),
               mean_reference_word_count=float(np.mean([len(r.split()) for r in ref])), empty_prediction_rate=float(np.mean([not h for h in hyp])),
               he_hit_token_limit=sum(g["tokens"] >= 384 for g in he), ml_hit_token_limit=sum(g["tokens"] >= 80 for g in ml))
    json.dump(out, open(HERE / f"{tag}_results.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False)); print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
