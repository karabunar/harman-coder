# Harman-Coder: Evolutionary Layer-Wise Weight Merging for Cross-Lingual Turkish Code Generation

Zero-backprop merge of a code specialist and a Turkish specialist that descend from the same base model (Qwen2.5-Coder-3B), with 6 block-wise mixing
weights found by CMA-ES.

Merged models: [Harman-Coder-3B-M2](https://huggingface.co/karabunar/Harman-Coder-3B-M2) and
[Harman-Coder-3B-M2n](https://huggingface.co/karabunar/Harman-Coder-3B-M2n) (non-commercial use, Qwen RESEARCH LICENSE).

## Conditions

| label | method | notes |
|---|---|---|
| B1, B2 | parents | code specialist / Turkish specialist |
| M1 | SLERP, t = 0.5 | baseline of the proposal |
| M2 | E-Merge (CMA-ES), as in the proposal | w ∈ [0,1]^6 (6 blocks × 6 layers), λ = 8, 10 generations, σ0 = 0.25, effective seed 161090 (see below), validation 15 MBPP-TR + 15 MLSUM-TR (`configs/evo.yml`) |
| M2n | E-Merge, norm-balanced | same search, but w_eff = w^0.396 and non-layer tensors pinned; validation 50 + 50, top-3 candidates re-validated on a fresh 40 + 40 split, effective seed 297898 (`configs/evo_n.yml`) |

**Search seeds.** The proposal specifies seed 0, and both searches were started with `--seed 0` (recorded as such in `results/evo_best.json`). The `cma` package, however,
treats 0 as "seed from the clock". The seeds actually used, 161090 (M2) and 297898 (M2n), were read from the search states (`results/search_seeds.json`); replaying CMA-ES with them and the
logged fitness values reproduces all 80 candidates of each search. `run_pipeline.sh` and `run_norm.sh` pass these values.

Fitness: `F = 0.6·pass@1 + 0.4·chrF++ − 0.2·SER`, all in %, on a validation split disjoint from every test set.

## Model lineage: the Turkish parent sits on top of the code parent

The proposal treats the parents as two independent fine-tunes of Qwen2.5-Coder-3B (theta0). The weights show that the Turkish parent B2 is instead an update of the code
parent B1 (Coder-3B-Instruct). With delta = theta_TR - theta_code (`results/tensor_diagnostics*`):
- in each of the 252 attention/MLP matrices the 128 largest singular values hold at least 99.76 % of the energy of delta (median 99.96 %);
- over all transformer layers delta is almost orthogonal to the code task vector tau_code = theta_code - theta0 (cos = -0.003), and
  ||tau_TR||^2 / (||tau_code||^2 + ||delta||^2) = 0.998, i.e. tau_TR = tau_code + delta;
- the embeddings differ by a relative 2e-4 and the final norm not at all.

This is the signature of a rank-128 (LoRA-type) update trained on B1. It is inferred from the weights; the model card does not state it.

Consequence: every merge in this repository is theta = theta_code + alpha_b * delta in the transformer layers, with alpha_b = 1 - w_eff (0 -> B1, 1 -> B2).
The search only decides how much of delta each block receives:

| layers | 0-5 | 6-11 | 12-17 | 18-23 | 24-29 | 30-35 | mean |
|---|--:|--:|--:|--:|--:|--:|--:|
| alpha, M2 | 0.49 | 0.90 | 0.70 | 0.20 | 0.84 | 0.43 | 0.59 |
| alpha, M2n | 0.20 | 0.75 | 0.35 | 0.23 | 0.45 | 0.30 | 0.38 |

**About M2n (an addition to the proposal).** It is a post-hoc variant, set up after the M2 HumanEvalPlus-TR results were available, so its comparison with M2
on that benchmark should be read as exploratory. It was designed from the norm ratio measured against theta0, ||tau_TR|| / ||tau_code|| = 3.0-3.2 per block
(`results/scr_analysis.csv`). Given the lineage above, this ratio is not an imbalance between two independent task vectors: tau_TR contains tau_code, and delta is
simply large compared with it. In practice the re-parametrisation w_eff = w^0.396 moves the search towards smaller alpha (its uniform starting point is alpha = 0.24
instead of 0.5). Pinning the non-layer tensors has almost no effect, because delta is close to zero there.

## Benchmark and metrics (this repository: code side)
- **Code:** `DogukanUrker/HumanEvalPlus-TR` (164 tasks): original assertions + EvalPlus extra inputs checked against the canonical solution, sandboxed Python,
  pass@1, Syntax Error Rate (SER), assertion/runtime-error rates. All models are decoded with the same settings (greedy, no repetition penalty, same end-of-sequence tokens; `gen_utils.load` overrides the `generation_config.json` that only B1 ships). *Dataset fix:* the translation renamed helper functions defined in the prompts (`poly -> polinom`, ...)
  while the tests still call the original names, so HumanEval/32, 38 and 50 fail for every model including the canonical solution; `eval_lib._aliases` adds aliases from the
  dataset's `rename_map` (canonical solutions: 164/164 pass; a constant `return None`: 0/164).
- **Statistics:** paired bootstrap 95 % CI (10 000 resamples over tasks, seed 0) and exact McNemar test.
- The Turkish side enters the CMA-ES fitness through chrF++ on an MLSUM-TR *validation* split (15 + 15 / 50 + 50 articles, disjoint from the test articles); the MLSUM-TR test evaluation and the Pareto analysis are not part of this repository.

## Results: HumanEvalPlus-TR (164 tasks)

| label | pass@1 | SER | assertion failures |
|---|--:|--:|--:|
| B1 (code parent) | 42.68 | 4.27 | 46.34 |
| B2 (Turkish parent) | 27.44 | 3.05 | 62.20 |
| M2 (E-Merge, proposal) | 35.98 | 2.44 | 56.10 |
| M2n (E-Merge, norm-balanced) | **43.29** | 1.22 | 48.78 |

Tables: `results/code_results.csv`, tests `results/significance.csv`; search logs `results/evo_log*.csv`.

Main findings (single seed; read with the confidence intervals in `results/significance.csv`):
- Both E-Merge models are significantly better than the Turkish parent B2 on code (McNemar p < 0.01).
- M2n is 7.3 pp above M2 (14/2 discordant tasks, p = 0.004) and statistically indistinguishable from the code parent B1 (p = 1.00);
  M2 is 6.7 pp below B1 (p = 0.043, not significant after a Bonferroni correction over the 6 pairwise tests). M2n applies less of delta than M2, but it also
  uses a larger validation set and a re-validation step, so this comparison does not isolate which change produced the gain.
- **H1** (uniform blends raise syntax/assertion errors) concerns the SLERP model and is not evaluated in this repository.
- **H2** (block-wise search beats static blending): the code comparison with SLERP (M1) is not part of this repository. For the link between sign conflict and the recipe,
  two analyses are reported (Spearman over 6 blocks, exact permutation p; |rho| >= 0.886 is needed for p < 0.05 with n = 6):
  - as defined in the proposal, with task vectors relative to theta0, block-wise SCR vs. w* (code weight): M2 attention +0.09 (p = 0.92), MLP -0.77 (p = 0.10);
    M2n attention -0.09 (p = 0.92), MLP -0.94 (p = 0.017) (`results/scr_vs_evo.json`, `results/scr_vs_evo_n.json`). The single value below 0.05 does not survive a
    Bonferroni correction over the 6 distinct correlations (2 searches x attention / MLP / cosine), and since tau_TR contains tau_code, SCR here does not measure a
    conflict between two independent updates;
  - following the lineage, sign disruption rate of delta relative to B1 vs. alpha: M2 all +0.37 (p = 0.50), attention -0.43 (p = 0.42), MLP +0.37 (p = 0.50);
    M2n all -0.03 (p = 1.00), attention -0.37 (p = 0.50), MLP -0.03 (p = 1.00) (`results/tensor_diagnostics_spearman.json`).

  Neither analysis gives reliable evidence that sign conflict explains the evolved weights. The two recipes rank the blocks similarly (rho(w*_M2, w*_M2n) = 0.83, p = 0.058).
- **H3** (common base => compatible weight space): B2 descends from B1 itself, so compatibility holds largely by construction. That both E-Merge models regain code ability
  relative to B2 is what moving from B2 back towards B1 would be expected to do; these parents do not test H3 independently.

## Which layers carry the Turkish adaptation? (validation data, descriptive)

delta is added to B1 in one 6-layer block at a time (`scripts/block_contribution.py`; 90 MBPP-TR tasks and 90 MLSUM-TR validation articles, paired bootstrap 95 % CI,
no multiple-comparison correction; no test set used, no model selected from it).

![Block contribution](results/block_contribution.png)

- chrF++ gains over B1 are concentrated in layers 6-11 (+5.2), 18-23 (+5.5) and 24-29 (+2.9); the intervals of the other three blocks include zero.
- No single block changes pass@1 detectably (-3.3 to +3.3 points; the intervals are wide). All layers together (B2) lose 17.8 points of pass@1 and do not gain chrF++.
- This supports treating blocks differently, but it does not show that the search found the best allocation: both searches gave layers 18-23 a small alpha (0.20, 0.23).
  Single-block changes do not capture interactions between blocks. Numbers: `results/block_contribution.csv`.

## Limitations
- One seed per search; 15 + 15 validation tasks (proposal) are noisy - re-validation of the
  top-3 candidates of the 50 + 50 search showed that search-validation scores are inflated by selection (e.g. 48.4 -> 39.7 on fresh data).
- theta_TR is a third-party fine-tune (Wikipedia CPT + data-science SFT), published as full weights; it is a weak code model, so "Turkish specialist" is domain-skewed.
- The parents are not independent (see Model lineage). delta carries no code training, so there is little reason to expect a merge to exceed B1 on code.
- Single shared RTX A4000. HumanEvalPlus-TR differences < 3-4 pp are within noise (n = 164).
- Model loading prints a spurious tokenizer-regex warning for the merged directories (tokenizer copied from Coder-Instruct); outputs are unaffected.

## Reproduce
```bash
pip install -r requirements.txt
source env.sh                                    # HF cache inside the project
for m in Qwen/Qwen2.5-Coder-3B Qwen/Qwen2.5-Coder-3B-Instruct; do python -c "from huggingface_hub import snapshot_download as s; s('$m', allow_patterns=['*.json','*.safetensors','*.txt','*.model'])"; done
python -c "from huggingface_hub import snapshot_download as s; s('zero9tech/Qwen2.5-Coder-3B-Data-Science-Insight-TR-7.6K', local_dir='merged_models/zero9_tr')"   # then apply the note below
bash scripts/run_pipeline.sh     # CMA-ES search (M2), MergeKit build + verify, HumanEvalPlus-TR eval of all models, SCR/Spearman
bash scripts/run_norm.sh         # M2n: norm-balanced search, re-validation, build, verify, eval, SCR/Spearman
python scripts/evaluate_code.py --stats-only   # pass@1 bootstrap / McNemar (also run after every evaluation)
python scripts/weight_analysis.py corr         # block-wise SCR vs w* (M2); `--tag n` for M2n
python scripts/weight_analysis.py delta        # per-layer analysis of theta_TR - theta_Instruct
python scripts/block_contribution.py           # which blocks carry the Turkish adaptation (validation data)
```
The CMA-ES search (`evo_search.py search` / `rerank`) needs the 6-block merge function, which is not part of this repository (`scripts/block_merge.py`
is only its interface). To evaluate the SLERP model (M1) with this pipeline, add its entry to `MODELS` in `scripts/common.py`.
Note: zero9's `config.json`/tokenizer files were replaced by the Coder-Instruct ones (`use_cache=false` and a list-valued `extra_special_tokens` break/slow transformers 4.57); weights are untouched.
Results explorer (per-task code and test outcome of the four models, and an interactive layer map; from cached files, no GPU) and its tests:
```bash
python demo/app.py               # http://127.0.0.1:7860
python -m pytest demo
```

Without a `.venv` (e.g. on Colab) the shell scripts use `python` and `mergekit-yaml` from `PATH`. On GPUs without native bf16 (e.g. a T4) models are loaded in
fp16 (`gen_utils.default_dtype`); all reported numbers are bf16 on an RTX A4000, so fp16 results may differ slightly.

Large artifacts (`merged_models/`, `.hf_cache/`, `.venv/`) are not part of the repository.

## Layout
- `scripts/evo_lib.py` chromosome (6 blocks -> 36 layers, + the norm-balanced parametrisation) and MergeKit recipe writer; `block_merge.py` interface of the 6-block merge function.
- `scripts/evo_search.py` `search` (CMA-ES and its fitness), `rerank` (fresh-split re-validation of the top-k candidates), `verify` (recipe == in-process merge, max rel. error 0.006, bf16 rounding).
- `scripts/block_contribution.py` one-block-at-a-time analysis of delta on validation data (`results/block_contribution.csv/png`; cached outputs in `results/generations/`).
- `scripts/eval_lib.py` benchmarks, sandbox, metrics; `gen_utils.py` batched greedy generation; `evaluate_code.py` HumanEvalPlus-TR + bootstrap / McNemar; `run_merges.sh` MergeKit runner.
- `scripts/weight_analysis.py` `compat` (basin compatibility; `--tr-only` skips the pairs that need Qwen2.5-3B), `scr` and `corr` (sign-conflict analysis: `results/scr_analysis.csv`, `scr_heatmap.png`,
  `scr_vs_evo.json/png` for M2, `scr_vs_evo_n.json/png` for M2n), `delta` (per-layer analysis of theta_TR - theta_Instruct: relative magnitude, sign disruption rate, cosine, top-128
  singular-value energy, block-level Spearman against the evolved recipes: `results/tensor_diagnostics*`).
- `demo/` results explorer (`app.py`), interactive layer map (`layer_map.py`) and their tests.
- `results/` CSV/JSON/PNG outputs, `results/generations/` raw model outputs and per-task status, `configs/` MergeKit recipes, `logs/` run logs (the local project path is replaced by `<repo>`), `benchmarks/` cached HumanEvalPlus-TR.

## Data and model licences
The code in this repository is under the MIT licence (`LICENSE`); data and models keep their own licences.
`benchmarks/humanevalplus_tr.jsonl` is a cached copy of `DogukanUrker/HumanEvalPlus-TR` (Apache-2.0). B1 (Qwen2.5-Coder-3B-Instruct) is under the
Qwen RESEARCH LICENSE (non-commercial), which also applies to the merged models built from it; zero9's model card states Apache-2.0.
