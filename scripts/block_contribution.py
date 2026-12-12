#!/usr/bin/env python
"""Which layers carry the Turkish adaptation? Descriptive analysis on validation data (never the test sets).

The tensors of ONE 6-layer block of the code parent B1 are replaced by those of the Turkish parent B2, i.e. B1 + delta in that block
(delta = theta_TR - theta_code); all other parameters stay B1. "all" replaces every parameter (= B2).
Each variant is scored on 90 MBPP-TR tasks (pass@1) and 90 MLSUM-TR validation articles (chrF++) and compared with B1:
paired bootstrap 95 % CI (10 000 resamples over items, seed 0). No multiple-comparison correction.

Outputs: results/generations/block_contribution.json (cached model outputs; delete it to regenerate),
results/block_contribution.csv, results/block_contribution.png
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from eval_lib import *
from evo_lib import _state_dict, LAYER_RE
from gen_utils import load, generate
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sacrebleu.metrics import CHRF

N = 90                                          # validation tasks / articles
BLOCK = N_LAYERS // N_BLOCKS
VARIANTS = ["B1"] + [f"block{b}" for b in range(N_BLOCKS)] + ["all"]
CACHE = RESULTS / "generations" / "block_contribution.json"


def replaced(variant, name):
    """Is parameter `name` taken from theta_TR in this variant?"""
    if variant in ("B1", "all"):
        return variant == "all"
    m = LAYER_RE.search(name)
    return bool(m) and int(m.group(1)) // BLOCK == int(variant[len("block"):])


def run_models(mbpp, articles):
    done = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if all(v in done for v in VARIANTS):
        return done
    tok, model = load(CODE_ID)
    code_sd, tr_sd = _state_dict(CODE_ID), _state_dict(str(TR_DIR))
    params = dict(model.named_parameters())
    for v in VARIANTS:
        if v in done:
            continue
        with torch.no_grad():
            for k, p in params.items():
                p.copy_((tr_sd if replaced(v, k) else code_sd)[k].to(p.dtype))
        completions = generate(tok, model, mbpp_prompts(mbpp), 256, bs=20, stop_strings=CODE_STOPS, desc=f"{v}:mbpp")
        status = [s for s, _ in run_many(mbpp_programs(mbpp, completions))]
        summaries = generate(tok, model, [t["prompt"] for t in articles], 80, bs=20, stop_strings=["###"], desc=f"{v}:mlsum")
        done[v] = dict(completions=completions, status=status, summaries=[clean_text(s) for s in summaries])
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(done, ensure_ascii=False))
    return done


def cut(text, n):
    """First n characters of text, without a partial last word."""
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0]


def compare(runs, references):
    """Every variant against B1: differences in chrF++ and pass@1 with paired bootstrap intervals.
    chrF++ weights recall (beta = 2), so longer summaries score higher while they are shorter than the references. The *_lm columns repeat
    the chrF++ comparison length-matched: for every article the summaries of B1 and of the variant are both cut to the shorter of the two."""
    metric = CHRF(word_order=2)
    stats = {v: np.array(metric._extract_corpus_statistics(runs[v]["summaries"], [references])) for v in VARIANTS}
    chrf = lambda s: metric._compute_score_from_stats(list(s.sum(0))).score       # corpus score of a (re)sample
    passed = {v: np.array([s == "passed" for s in runs[v]["status"]], float) for v in VARIANTS}
    idx = np.random.default_rng(0).integers(0, N, (10000, N))
    boot_b1 = np.array([chrf(stats["B1"][i]) for i in idx])
    rows = []
    for v in VARIANTS:
        c_lo, c_hi = np.percentile(np.array([chrf(stats[v][i]) for i in idx]) - boot_b1, [2.5, 97.5])
        d = 100 * (passed[v] - passed["B1"])
        p_lo, p_hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        n = [min(len(a), len(b)) for a, b in zip(runs[v]["summaries"], runs["B1"]["summaries"])]
        lm_v, lm_b = (np.array(metric._extract_corpus_statistics([cut(t, k) for t, k in zip(runs[x]["summaries"], n)], [references]))
                      for x in (v, "B1"))
        l_lo, l_hi = np.percentile([chrf(lm_v[i]) - chrf(lm_b[i]) for i in idx], [2.5, 97.5])
        rows.append(dict(variant=v, pass_at_1=100 * passed[v].mean(), dpass=d.mean(), dpass_lo=p_lo, dpass_hi=p_hi,
                         chrf=chrf(stats[v]), dchrf=chrf(stats[v]) - chrf(stats["B1"]), dchrf_lo=c_lo, dchrf_hi=c_hi,
                         syntax_error_pct=rates(runs[v]["status"])["syntax_error_pct"],
                         mean_chars=float(np.mean([len(t) for t in runs[v]["summaries"]])),
                         dchrf_lm=chrf(lm_v) - chrf(lm_b), dchrf_lm_lo=l_lo, dchrf_lm_hi=l_hi))
    return pd.DataFrame(rows)


def figure(df, path):
    ink, muted, grid, blue = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "text.color": ink, "xtick.color": muted, "ytick.color": ink})
    d = df[df.variant != "B1"]
    names = [f"Layers {b * BLOCK}–{b * BLOCK + BLOCK - 1}" for b in range(N_BLOCKS)] + [f"All {N_LAYERS} layers (B2)"]
    ypos = list(range(N_BLOCKS)) + [N_BLOCKS + .6]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, gridspec_kw=dict(wspace=0.08))
    panels = (("dchrf_lm", "Turkish summarisation, length-matched\nΔ chrF++ vs. B1 (points; grey: not matched)", (-14, 10)),
              ("dpass", "Code generation\nΔ pass@1 vs. B1 (pp)", (-29, 14)))
    for ax, (col, title, xlim) in zip(axs, panels):
        ax.axvline(0, color=muted, lw=1)
        for y, (_, r) in zip(ypos, d.iterrows()):
            if col == "dchrf_lm":                       # the unmatched difference, which follows summary length
                ax.plot([r.dchrf_lo, r.dchrf_hi], [y + .3, y + .3], color="#b9b8b3", lw=1.5, solid_capstyle="round")
                ax.plot(r.dchrf, y + .3, "o", ms=4, color="#b9b8b3", zorder=2)
            v, lo, hi = r[col], r[f"{col}_lo"], r[f"{col}_hi"]
            ax.plot([lo, hi], [y, y], color=blue, lw=2, solid_capstyle="round")
            ax.plot(v, y, "D" if r.variant == "all" else "o", ms=8, mfc=blue if lo > 0 or hi < 0 else "white", mec=blue, mew=2, zorder=3)
            ax.annotate("0.0" if abs(v) < .05 else f"{v:+.1f}".replace("-", "−"), (v, y), xytext=(0, 7.5), textcoords="offset points",
                        ha="center", fontsize=8, zorder=4, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
        ax.axhline(N_BLOCKS - .2, color=grid, lw=1)
        ax.set_title(title, fontsize=9); ax.set_xlim(*xlim); ax.xaxis.grid(True, color=grid, lw=.8); ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axs[0].set_yticks(ypos, names); axs[0].set_ylim(N_BLOCKS + 1.2, -.7)
    handles = [Line2D([], [], marker="o", ls="", ms=7, mew=2, mec=blue, mfc=f, label=l) for f, l in ((blue, "95 % CI excludes 0"), ("white", "95 % CI includes 0"))]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.07), fontsize=8)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    mbpp, articles = mbpp_tr_val(N), mlsum("validation", N)
    df = compare(run_models(mbpp, articles), [t["reference"] for t in articles])
    df.to_csv(RESULTS / "block_contribution.csv", index=False)
    figure(df, RESULTS / "block_contribution.png")
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
