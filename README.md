# Harman-Coder: Evolutionary Layer-Wise Weight Merging for Cross-Lingual Turkish Code Generation

Zero-backprop merge of a code specialist and a Turkish specialist that descend from the same base model (Qwen2.5-Coder-3B), with 6 block-wise mixing
weights found by CMA-ES.

Merged models: [Harman-Coder-3B-M2](https://huggingface.co/karabunar/Harman-Coder-3B-M2) and
[Harman-Coder-3B-M2n](https://huggingface.co/karabunar/Harman-Coder-3B-M2n) (non-commercial use, Qwen RESEARCH LICENSE).

## Conditions

| label | method | notes |
|---|---|---|
| B1, B2 | parents | code specialist / Turkish specialist |
| M1 | SLERP, t = 0.5 | baseline of the proposal (`configs/slerp.yml`) |
| M2 | E-Merge (CMA-ES), as in the proposal | w ∈ [0,1]^6 (6 blocks × 6 layers), λ = 8, 10 generations, σ0 = 0.25, effective seed 161090 (see below), validation 15 MBPP-TR + 15 MLSUM-TR (`configs/evo.yml`) |
| M2n | E-Merge, norm-balanced | same search, but w_eff = w^0.396 and non-layer tensors pinned; validation 50 + 50, top-3 candidates re-validated on a fresh 40 + 40 split, effective seed 297898 (`configs/evo_n.yml`) |

**Search seeds.** The proposal specifies seed 0, and both searches were started with `--seed 0` (recorded as such in `results/evo_best.json`). The `cma` package, however,
treats 0 as "seed from the clock". The seeds actually used, 161090 (M2) and 297898 (M2n), were read from the search states (`results/search_seeds.json`); replaying CMA-ES with them and the
logged fitness values reproduces all 80 candidates of each search. `run_pipeline.sh` and `run_norm.sh` pass these values.

Fitness: `F = 0.6·pass@1 + 0.4·chrF++ − 0.2·SER`, all in %, on a validation split disjoint from every test set.

## Model lineage: the Turkish parent sits on top of the code parent

The proposal treats the parents as two independent fine-tunes of Qwen2.5-Coder-3B (theta0). The weights show that the Turkish parent B2 is instead an update of the code
parent B1 (Coder-3B-Instruct). With delta = theta_TR - theta_code (`results/tensor_diagnostics*`):
- in each of the 252 attention/MLP matrices the 128 largest singular values hold at least 99.76 % of the energy of delta (median 99.96 %), and the spectrum drops
  at exactly this rank: the 128th singular value is a median 16 times the 129th (at least 5 times in 217 matrices), the 127th a median 1.04 times the 128th
  (`results/delta_spectral_gap.csv`);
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
- **Code:** `DogukanUrker/HumanEvalPlus-TR` (164 tasks): original assertions + EvalPlus extra inputs checked against the canonical solution, each program in its own Python process (10 s, 4 GB),
  pass@1, Syntax Error Rate (SER), assertion/runtime-error rates. All models are decoded with the same settings (greedy, no repetition penalty, same end-of-sequence tokens; `gen_utils.load` overrides the `generation_config.json` that only B1 ships). *Dataset fix:* the translation renamed helper functions defined in the prompts (`poly -> polinom`, ...)
  while the tests still call the original names, so HumanEval/32, 38 and 50 fail for every model including the canonical solution; `eval_lib._aliases` adds aliases from the
  dataset's `rename_map` (canonical solutions: 164/164 pass; a constant `return None`: 0/164). Outputs on the extra inputs are compared with a tolerance for floats, also inside lists and tuples (without this, HumanEval/21 fails for correct solutions).
- **Statistics:** paired bootstrap 95 % CI (10 000 resamples over tasks, seed 0) and exact McNemar test.
- The Turkish side enters the CMA-ES fitness through chrF++ on an MLSUM-TR *validation* split (15 + 15 / 50 + 50 articles, disjoint from the test articles); the MLSUM-TR test evaluation and the Pareto analysis are not part of this repository.

## Results: HumanEvalPlus-TR (164 tasks)

| label | pass@1 | SER | assertion failures |
|---|--:|--:|--:|
| B1 (code parent) | 43.29 | 4.27 | 45.73 |
| B2 (Turkish parent) | 28.05 | 3.05 | 61.59 |
| M1 (SLERP, t = 0.5) | 39.63 | 3.05 | 51.22 |
| M2 (E-Merge, proposal) | 36.59 | 2.44 | 55.49 |
| M2n (E-Merge, norm-balanced) | 43.90 | 1.22 | 48.17 |
| uniform alpha = 0.38 (mean alpha of M2n; post-hoc control) | 43.90 | 1.22 | 48.17 |
| uniform alpha = 0.50 (post-hoc control) | 39.63 | 1.83 | 51.22 |
| uniform alpha = 0.59 (mean alpha of M2; post-hoc control) | 36.59 | 3.05 | 55.49 |
| DARE (density 0.3, alpha 0.4; selected on validation) | 37.20 | 0.61 | 54.27 |

Tables: `results/code_results.csv`, tests `results/significance.csv`; search logs `results/evo_log*.csv`.

**Block-wise vs. uniform.** A uniform blend theta_code + alpha * delta with the mean alpha of each block-wise merge scores the same pass@1 as that merge:
alpha = 0.38 vs. M2n 3/3 discordant tasks, alpha = 0.59 vs. M2 4/4 (both McNemar p = 1.0; `results/alpha_controls*.csv`). The M2n-M2 difference is accounted for by
the mean alpha; no effect of the block-wise allocation on code is measured. Selected by the search fitness with the M2n protocol, the single coefficient is alpha = 0,
i.e. B1 (`results/alpha_best.json`). These baselines were added after the main experiments (`scripts/alpha_sweep.py`, `scripts/delta_methods.py`).

**Chat template (post-hoc control).** The table above decodes every model in completion mode. Through the chat template (`scripts/chat_eval.py`,
`results/chat_control*.csv`) pass@1 is 62.20 (B1), 29.27 (B2), 45.73 (M1), 40.24 (M2) and 50.00 (M2n): the order is the same, B2 stays low (so its weak code accuracy is not a
decoding artefact), but M2n is 12.2 pp below B1 (6/26 discordant tasks, McNemar p < 0.001). The parity of M2n with B1 holds in completion mode only.

Main findings (single seed; read with the confidence intervals in `results/significance.csv`):
- Both E-Merge models are significantly better than the Turkish parent B2 on code (McNemar p < 0.01).
- M2n is 7.3 pp above M2 (14/2 discordant tasks, p = 0.004) and statistically indistinguishable from the code parent B1 (p = 1.00);
  M2 is 6.7 pp below B1 (p = 0.043, not significant after a Bonferroni correction over the 10 pairwise tests). M2n applies less of delta than M2, and the
  uniform controls above show that this alone accounts for the difference: alpha = 0.38 scores what M2n scores and alpha = 0.59 what M2 scores.
- **H1** (uniform blends raise syntax/assertion errors) is not supported on the code side: M1 has a syntax error rate of 3.05 % (parents 4.27 and 3.05 %) and an
  assertion failure rate of 51.22 % (parents 45.73 and 61.59 %), i.e. it lies between the parents. M1 solves exactly the tasks that the uniform linear blend with
  alpha = 0.5 solves.
- **H2** (block-wise search beats static blending): on code neither block-wise merge differs significantly from M1 (M2 -3.0 pp, p = 0.27; M2n +4.3 pp, p = 0.065),
  and uniform blends with the same mean alpha score the same (see above). For the link between sign conflict and the recipe,
  two analyses are reported (Spearman over 6 blocks, exact permutation p; |rho| >= 0.886 is needed for p < 0.05 with n = 6):
  - as defined in the proposal, with task vectors relative to theta0, block-wise SCR vs. w* (code weight): M2 attention +0.09 (p = 0.92), MLP -0.77 (p = 0.10);
    M2n attention -0.09 (p = 0.92), MLP -0.94 (p = 0.017) (`results/scr_vs_evo.json`, `results/scr_vs_evo_n.json`). The single value below 0.05 does not survive a
    Bonferroni correction over the 10 correlations reported here and in the next item (threshold 0.005), nor over the 6 SCR / cosine ones alone (0.0083), and since tau_TR contains tau_code, SCR here does not measure a
    conflict between two independent updates;
  - following the lineage, sign disruption rate of delta relative to B1 vs. alpha: M2 all +0.37 (p = 0.50), attention -0.43 (p = 0.42), MLP +0.37 (p = 0.50);
    M2n all -0.03 (p = 1.00), attention -0.37 (p = 0.50), MLP -0.03 (p = 1.00) (`results/tensor_diagnostics_spearman.json`).

  Neither analysis gives reliable evidence that sign conflict explains the evolved weights. The two recipes rank the blocks similarly (rho(w*_M2, w*_M2n) = 0.83, p = 0.058).
- **H3** (common base => compatible weight space): B2 descends from B1 itself, so compatibility holds largely by construction. That both E-Merge models regain code ability
  relative to B2 is what moving from B2 back towards B1 would be expected to do; these parents do not test H3 independently.

## External reference: a Turkish-first 9B model
Not a merge and not part of the hypotheses: one run of Bilge-9B-base (`BILGEM-AI/Bilge-9B-base`, trained from scratch, about three times the parameters of the
models above) on the same two held-out benchmarks, with the same prompts, greedy decoding, stop strings, token limits and scoring code. It has its own vocabulary
and no base in common with the parents, so it cannot enter a merge. In bf16 it does not fit a 16 GB GPU; the recorded run uses a 5-bit quantised copy
(GGUF Q5_K_M) served by llama.cpp, so the numbers describe that quantised model under a different runtime.

| Model | Code pass@1 (%) | Corpus chrF++ | Mean prediction words |
|---|---:|---:|---:|
| Bilge-9B-base, Q5_K_M (external) | 28.05 | 32.69 [30.29, 35.15] | 22.34 |
| M2n (exploratory) | 43.90 | 28.78 | 18.56 |
| M2 | 36.59 | 30.06 | 20.75 |
| M1 | 39.63 | 28.48 | 18.92 |

- Code: 46 of 164 tasks, the same count as B2 on different tasks (19 / 19 discordant). Below M2n by 15.9 pp (95 % CI [7.9, 23.8], McNemar p < 0.001), M1 by 11.6
  ([4.3, 18.9], p = 0.003), M2 by 8.5 ([1.2, 16.5], p = 0.038) and B1 by 15.2 ([7.9, 22.6], p < 0.001); not corrected for multiple comparisons
  (`results/external/bilge9b_Q5_K_M_code_significance.csv`).
- Turkish: the highest chrF++ of all models. The interval is a bootstrap over the 250 articles and is not paired with the other models; its summaries are the closest
  to the reference length (25.2 words), and chrF++ on short summaries follows length. 10 of the 250 test articles are repeated in the dataset (240 distinct).
- 18 of 164 code completions and 37 of 250 summaries reached the token limit (384 / 80 tokens of the model's own tokenizer).

```bash
python scripts/external_reference.py                                                    # rescore the recorded generations (CPU)
python scripts/external_reference.py --gguf <model.gguf> --llama-server <llama-server>   # new run (GPU)
```

## Which layers carry the Turkish adaptation? (validation data, descriptive)

delta is added to B1 in one 6-layer block at a time (`scripts/block_contribution.py`; 90 MBPP-TR tasks and 90 MLSUM-TR validation articles, paired bootstrap 95 % CI,
no multiple-comparison correction; no test set used, no model selected from it).

![Block contribution](results/block_contribution.png)

- Without length matching, chrF++ rises over B1 in layers 6-11 (+5.2), 18-23 (+5.5) and 24-29 (+2.9). These are the three variants that write the longest summaries
  (156, 161, 147 characters on average; B1 127, references 198), and chrF++ weights recall. With the summaries of B1 and of the variant cut to the same length per
  article, the differences are +0.9, +0.1 and -0.2 and their intervals include zero (`dchrf_lm*` columns). **The apparent chrF++ gains are a length effect; no block
  detectably improves Turkish summaries.** The same effect applies to the chrF++ term of the search fitness.
- No single block changes pass@1 detectably (-3.3 to +3.3 points; the intervals are wide). All layers together (B2) lose 17.8 points of pass@1 and 3.5 points of chrF++
  (length-matched: -10.1); at least 39 of the 90 B2 summaries contain advice phrases from its data-science instruction data instead of a summary (0 for B1).
- Single-block changes do not capture interactions between blocks. Numbers: `results/block_contribution.csv`.

## Limitations
- One seed per search; 15 + 15 validation tasks (proposal) are noisy - re-validation of the
  top-3 candidates of the 50 + 50 search showed that search-validation scores are inflated by selection (e.g. 48.4 -> 39.7 on fresh data).
- The search fitness has a noise floor of several points. The MergeKit-built M2n scores 39.7 on the re-validation split where the same recipe merged in process
  scores 44.3 (the logged value); the weights differ only by bf16 rounding (`evo_search.py rescore`, `check_inprocess.py`). With identical weights, generation batch
  sizes 20 / 10 / 5 / 1 give 46.5 / 47.9 / 47.0 / 48.1 (M2n, search split) and 62.3 / 58.4 / 62.4 / 62.4 (M2) (`check_batchsize.py`). The values logged during the
  searches (49.0 and 62.6) are not reproduced exactly; `generate` halves the batch on CUDA OOM, which was not logged at the time. The choice among the top
  candidates is within this noise.
- theta_TR is a third-party fine-tune (Wikipedia CPT + data-science SFT), published as full weights; it is a weak code model, so "Turkish specialist" is domain-skewed.
- The parents are not independent (see Model lineage). delta carries no code training, so there is little reason to expect a merge to exceed B1 on code.
- Single shared RTX A4000. HumanEvalPlus-TR differences < 3-4 pp are within noise (n = 164).
- The Turkish axis is weak: on the validation articles B2 scores below B1 in chrF++ (it is a data-science chat fine-tune, not a general Turkish model), and chrF++ on
  short summaries follows output length (see the block analysis). With this metric the two parents do not span a code-language trade-off.
- The HumanEvalPlus-TR prompts contain no Turkish diacritics (0 of 164 prompts), while the MBPP-TR validation prompts do; search and test differ in orthography.
- Both parents are chat models but are decoded in completion mode without a chat template (zero9's template is kept in `merged_models/zero9_tr/_orig`). This is the
  same for every model; the chat-template control changes the absolute numbers and the distance of the merges to B1, not the order of the models.
- "Sandbox" means a separate interpreter process with a time and memory limit; it does not isolate the file system or the network.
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
python scripts/weight_analysis.py gap          # singular-value drop of delta at rank 128
python scripts/block_contribution.py           # which blocks carry the Turkish adaptation (validation data)
python scripts/alpha_sweep.py                  # single-coefficient baseline, selected with the M2n protocol
python scripts/alpha_sweep.py --controls 0.38,0.5,0.59   # post-hoc: uniform blends at fixed alpha on HumanEvalPlus-TR, no selection
python scripts/delta_methods.py                # trim / DARE on delta, selected with the M2n protocol
python scripts/check_repro.py                  # CPU: replay both searches from their seeds; canonical solutions 164/164, `return None` 0/164
python scripts/check_inprocess.py              # champions merged in process, scored on their validation splits (noise check)
python scripts/check_batchsize.py              # the same champions scored at generation batch sizes 20 / 10 / 5 / 1 (noise check)
python scripts/chat_eval.py                    # post-hoc: HumanEvalPlus-TR through the chat template instead of raw completion
python scripts/evo_search.py rescore           # search fitness of the built M2 vs. the logged champion (M2n: --tag n --model evo_n --nval 50)
```
The CMA-ES search (`evo_search.py search` / `rerank`) needs the 6-block merge function, which is not part of this repository (`scripts/block_merge.py`
is only its interface). M1 is built with `bash scripts/run_merges.sh slerp` and evaluated like the other models (`evaluate_code.py --models M1`).
Note: zero9's `config.json`/tokenizer files were replaced by the Coder-Instruct ones (`use_cache=false` and a list-valued `extra_special_tokens` break/slow transformers 4.57); weights are untouched.
Results explorer (per-task code and test outcome of B1, B2, M2 and M2n, and an interactive layer map; from cached files, no GPU) and its tests:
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
- `scripts/alpha_sweep.py` single-coefficient baseline and fixed-alpha controls; `scripts/delta_methods.py` trim / DARE baselines on delta.
- `scripts/block_contribution.py` one-block-at-a-time analysis of delta on validation data (`results/block_contribution.csv/png`; cached outputs in `results/generations/`).
- `scripts/eval_lib.py` benchmarks, sandbox, metrics; `gen_utils.py` batched greedy generation; `evaluate_code.py` HumanEvalPlus-TR + bootstrap / McNemar; `run_merges.sh` MergeKit runner.
- `scripts/weight_analysis.py` `compat` (basin compatibility; `--tr-only` skips the pairs that need Qwen2.5-3B), `scr` and `corr` (sign-conflict analysis: `results/scr_analysis.csv`, `scr_heatmap.png`,
  `scr_vs_evo.json/png` for M2, `scr_vs_evo_n.json/png` for M2n), `delta` (per-layer analysis of theta_TR - theta_Instruct: relative magnitude, sign disruption rate, cosine, top-128
  singular-value energy, block-level Spearman against the evolved recipes: `results/tensor_diagnostics*`).
- `scripts/external_reference.py` external reference point through llama.cpp (`results/external/`: code generations, per-task status, tests, summary).
- `demo/` results explorer (`app.py`), interactive layer map (`layer_map.py`) and their tests.
- `results/` CSV/JSON/PNG outputs, `results/generations/` raw model outputs and per-task status, `configs/` MergeKit recipes, `logs/` run logs (the local project path is replaced by `<repo>`), `benchmarks/` cached HumanEvalPlus-TR.

## Data and model licences
The code in this repository is under the MIT licence (`LICENSE`); data and models keep their own licences.
`benchmarks/humanevalplus_tr.jsonl` is a cached copy of `DogukanUrker/HumanEvalPlus-TR` (Apache-2.0). B1 (Qwen2.5-Coder-3B-Instruct) is under the
Qwen RESEARCH LICENSE (non-commercial), which also applies to the merged models built from it; zero9's model card states Apache-2.0.
`results/external/` holds outputs of Bilge-9B-base, which is distributed under its own licence and naming policy (see its model card); no weights are included,
and the outputs are not statements of its publisher.

## Terminal reproduction and recorded L4 experiments

This section extends the original code-benchmark documentation above. The
six-block implementation, linguistic evaluation, profiling and scientific
analysis are now implemented. Earlier statements describing these as absent
refer to the original repository state. The original results, coefficients,
fitness definition and code significance analyses are unchanged.

The reviewed recorded run is [results/l4_01](results/l4_01/README.md). Its original
CSV/JSON/YAML/PNG files are preserved, including historical Colab paths in
metadata. These paths must not be used as runtime defaults. New experiments
use `results/runs/` (ignored by Git); do not write into `results/l4_01/`.

### Environment and offline CPU validation

Use a Python environment with the dependencies in `requirements.txt`. Install
dependencies explicitly, after selecting a CUDA-compatible PyTorch build:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
source env.sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:capture -p no:cacheprovider tests -q
bash -n scripts/run_language_pipeline.sh
```

Installation is a manual step; neither validation nor the pipeline installs or
upgrades packages. The recorded environment is in
[environment.json](results/l4_01/environment.json): Python 3.13.18,
PyTorch **2.14.1+cu130**, CUDA 13.0, transformers 4.57.3, mergekit 0.1.4,
sacrebleu 2.6.0. The notebook preserved the installed CUDA-compatible PyTorch;
the requirement pin lacks the `+cu130` build suffix. Check the installed build
instead of assuming that a CPU wheel or a different CUDA build is equivalent.
Full equivalent experiments require CUDA and native BF16 support, not an L4
name check. Analysis-only reproduction needs CPU, NumPy and matplotlib; it
does not need PyTorch, models, dataset access, MergeKit or Google Drive.

### Portable checkpoint preparation and verification

Preparation is cache-only by default. An explicit `--download` permits model
downloads during a future experiment. Valid checkpoints are reused. Incomplete
checkpoints cause an error unless `--repair-incomplete` is given; originals are
then quarantined only after their replacement has validated. B2 config/tokenizer
files are copied from B1 with originals retained under `_orig/`; B2 weights are
never edited. M2/M2n use the published checkpoints named in the original notebook.

```bash
python scripts/prepare_language_models.py --download
# Cache-only invocation (after preparation):
python scripts/prepare_language_models.py
# Real GPU verification; run explicitly, not during offline unit testing:
python scripts/verify_block_merge.py --output results/runs/verification_01.json
```

The successful notebook repair is built in: HF identifiers are resolved to
cached local paths and substituted into copies at
`merged_models/local_merge_recipes/`. Only parent paths change; all coefficients,
filters, methods and BF16 recipe dtypes are preserved. Original `configs/*.yml`
files are never rewritten. No runtime monkey-patching is necessary:

```bash
python scripts/profile_efficiency.py merge --models M1,M2,M2n \
  --recipe-dir merged_models/local_merge_recipes \
  --output-dir results/runs/merge_example_01
```

Omitting `--recipe-dir` preserves the original profiling CLI behavior. Never use
the archived Colab recipe copies as portable runtime recipes; regenerate local
copies for the current cache paths.

### Complete terminal experiment pipeline

```bash
# Models/datasets must already be cached; no downloads are enabled by default.
bash scripts/run_language_pipeline.sh --output-dir results/runs/experiment_01
# Alternatively, explicitly authorize preparation/data downloads for a new run:
bash scripts/run_language_pipeline.sh --output-dir results/runs/experiment_02 --allow-downloads
```

The runner prepares models, runs CPU tests, performs real M2/M2n LayerMerger
verification, evaluates a five-model 20-article pilot and 250-article final test,
profiles generation and construction three times each, then runs convergence,
comparison/Pareto, paired linguistic bootstrap (1000 resamples, seed 0) and
efficiency analysis. It never reruns CMA-ES or the existing code benchmark.
Pilot results are a technical check, not a basis for selecting settings.

Language evaluation uses test indices 0–19 / 0–249, batch 20, 80 new tokens,
the existing one-shot completion prompt, greedy decoding and `###` stopping.
Profiling uses validation indices 0–19, batch 1 and 80 new tokens. Rotated orders
match the executed notebook exactly:

| Repeat | Generation | Construction |
|---|---|---|
| 1 | B1, B2, M1, M2, M2n | M1, M2, M2n |
| 2 | B2, M1, M2, M2n, B1 | M2, M2n, M1 |
| 3 | M1, M2, M2n, B1, B2 | M2n, M1, M2 |

Profiling temporary checkpoints are written on the repository's local filesystem,
then completed measurement records are copied to the configurable output tree.
Use the same local storage conditions when comparing construction latency.
`pipeline_state.json` records hashes of completed stage outputs and code. Repeat
the same command to reuse matching stages and resume language batch checkpoints.
Changed completed outputs, different settings/code or incomplete non-language
stages fail explicitly: preserve them for inspection and choose a new output
directory. Preparation also offers `--repair-incomplete` for checkpoint repair.

### Analysis-only reproduction, including CSV-only figures

```bash
bash scripts/run_language_pipeline.sh --analysis-only \
  --input-dir results/l4_01 --output-dir results/runs/l4_redraw_01
# The equivalent direct CPU command:
python scripts/analyze_language.py figures --recorded-dir results/l4_01 \
  --output-dir results/runs/l4_redraw_direct_01
# Recalculate hardware summaries from recorded profiling CSVs/metadata:
python scripts/analyze_language.py efficiency \
  --generation-dirs results/l4_01/profiling/l4_generation_{01,02,03} \
  --merge-dirs results/l4_01/profiling/l4_merge_{01,02,03} \
  --output-dir results/runs/l4_efficiency_recalculated_01
python scripts/analyze_language.py convergence --output-dir results/runs/convergence_recalculated_01
```

Analysis-only dispatch returns before model preparation or any CUDA check. It
forbids `--allow-downloads`, redraws all eight figures from saved numeric CSVs
and preserves saved bootstrap intervals. It does **not** recompute bootstrap or
verify omitted article alignment. Reference/output JSONL files are withheld
pending redistribution review; see the [recorded-run licensing note](results/l4_01/README.md).
To recompute corpus scores/paired bootstrap, supply the original JSONL files,
unchanged metadata and CSV in a private directory, then explicitly run:

```bash
python scripts/analyze_language.py compare --code-results results/code_results.csv \
  --language-dir /path/to/private/l4_01/language/final \
  --bootstrap --resamples 1000 --seed 0 --output-dir results/runs/private_comparison_01
```

### Recorded L4 observations

The recorded GPU is NVIDIA L4, using BF16. Real-weight verification compared
434 tensors/model, streaming reference tensors and checking omitted tied aliases.
Maximum relative errors were **0.0043475181 (M2)** and **0.0058073099 (M2n)**,
both below the fixed **0.01** tolerance. Mean relative errors were 0.0024957073
and 0.0026941347. Full precision values are preserved in the verification JSON.

| Model | Code pass@1 (%) | Corpus chrF++ | Mean prediction words | Pareto |
|---|---:|---:|---:|---|
| B1 | 43.29 | 27.6453 | 17.780 | no |
| B2 | 28.05 | 20.4033 | 29.332 | no |
| M1 | 39.63 | 28.4793 | 18.916 | no |
| M2 | 36.59 | 30.0597 | 20.752 | yes |
| M2n (exploratory) | 43.90 | 28.7812 | 18.564 | yes |

These are the recorded 164-task code benchmark and 250-article MLSUM-TR test
scores; empty prediction rates are zero and mean reference length is 25.224
words. The empirical frontier among these five points is M2 and M2n; this does
not establish a population frontier or uniform superiority.

Paired percentile 95% bootstrap intervals (1000 resamples, seed 0), in chrF++ points:
These are pointwise intervals without a multiple-comparison correction.

| Comparison | Difference | 95% CI |
|---|---:|---|
| M2 − M1 | +1.5804 | [0.5653, 2.5707] |
| M2 − B2 | +9.6565 | [7.6640, 11.8962] |
| M2n − M1 (exploratory) | +0.3019 | [−0.7626, 1.2927] |
| M2n − B2 (exploratory) | +8.3780 | [6.4356, 10.3837] |

The M2–M1 interval is positive on this dataset/metric; chrF++ remains sensitive
to summary length. The M2n–M1 interval including zero establishes neither
equivalence nor absence of degradation. No new code significance tests are added.

All models used **6265.973248 MB peak allocated** and **6297.747456 MB peak
reserved** memory (decimal MB); across the three recorded repetitions these
memory SDs are zero. Generation throughput and final construction are mean ±
sample SD across three runs:

| Model | Tokens/sec | Final construction (s) |
|---|---:|---:|
| B1 | 16.1003 ± 0.0298 | not applicable |
| B2 | 18.1596 ± 0.1434 | not applicable |
| M1 | 17.1749 ± 0.2250 | 90.6204 ± 3.2047 |
| M2 | 17.1779 ± 0.0946 | 41.4102 ± 1.5075 |
| M2n | 16.9994 ± 0.1121 | 40.1575 ± 0.6633 |

Timing excludes model loading, tokenization, warm-up and file writing for
generation, but includes prefill and decoding. Counts include generated EOS/stop
IDs. Construction measures the complete offline MergeKit invocation, including
reading cached parents and writing the checkpoint. It **excludes CMA-ES search**.
Historical RTX A4000 recorded generation-time sums are 1639 s (M2) and 5286 s
(M2n), excluding preparation, generation 0, reranking and final construction;
they are not full optimization times and must not be added to L4 construction
times as if measured on one platform. These data do not show faster end-to-end
evolutionary optimization.

M2n remains a post-hoc exploratory extension. Each search used a single effective
seed (161090 / 297898), and their validation protocols differ (15+15 versus
50+50 plus 40+40 reranking). Three profiling repetitions quantify hardware
measurement variability, not search-seed variability. Package/hardware changes,
BF16 rounding, shared GPU load, caches and storage conditions limit exact replay.
The recorded B1 snapshot revision is `488639f1ff808d1d3d0ba301aef8c11461451ec5`.
Published M2/M2n repository identifiers were recorded without immutable revision
pins; reuse known cached checkpoints when possible. A later upstream download
cannot be assumed to recover byte-identical weights from those identifiers alone.
