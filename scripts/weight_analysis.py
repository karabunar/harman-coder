#!/usr/bin/env python
"""Weight-space analyses of the two parents. Subcommands:

compat   basin compatibility: relative weight distance ||A - B|| / ||B|| between pairs of models, averaged over a sample of tensors
         (3 projections in 4 layers + the embedding). Small distances (< ~0.1) mean the models were fine-tuned from the same base.
         -> results/compat_scan.json
scr      layer-wise sign-conflict rate (SCR) + cosine similarity between the task vectors tau_code = theta_code - theta0 and
         tau_TR = theta_TR - theta0, per module (q, k, v, o, gate, up, down).   -> results/scr_analysis.csv, scr_block_summary.csv, scr_heatmap.png
corr     block-wise SCR (parameter-count weighted, blocks of 6 layers) against the 6-block CMA-ES chromosome w*: Spearman rho with an EXACT
         permutation p-value (6! = 720; with n = 6 the asymptotic p is unreliable, |rho| >= 0.886 is needed for p < 0.05 two-sided).
         --tag "" = M2, --tag n = M2n.   -> results/scr_vs_evo[_n].json / .png
delta    per-layer diagnostics of the single Turkish delta = theta_TR - theta_Instruct (B2 - B1), per projection:
             rdm            ||delta||_F / ||theta_I||_F                       relative delta magnitude
             sdr            share of weights with sign(theta_I + delta) != sign(theta_I)   sign disruption rate
             cos_delta      cos(delta, theta_I)
             cos_tr         cos(theta_TR, theta_I)
             top128_energy  share of ||delta||_F^2 in the 128 largest singular values (low-rank check; skipped with --no-svd)
         and block-level SDR against the Turkish share alpha_b = 1 - w_eff of each evolved recipe (exact permutation p). The correlation is
         not computed over the 36 layers, because the layers of one block share a single weight (n would be inflated).
         -> results/tensor_diagnostics.csv, tensor_diagnostics_layers.csv, tensor_diagnostics_spearman.json, tensor_diagnostics_heatmap.png
gap      rank check of the same delta: singular values 127, 128 and 129 of every projection. A rank-128 update shows a drop between the
         128th and the 129th value and none between the 127th and the 128th.   -> results/delta_spectral_gap.csv"""
import sys, os, json, argparse, itertools
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from evo_lib import eff_weight
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import spearmanr
from safetensors import safe_open
from huggingface_hub import snapshot_download

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]; MLP = ["gate_proj", "up_proj", "down_proj"]
MODULES = ATTN + MLP
RANK = 128


# ---------------- shared ----------------
class Lazy:
    def __init__(self, path):
        d = path if os.path.isdir(path) else snapshot_download(path, allow_patterns=["*.json", "*.safetensors"])
        self.idx = {}
        for f in sorted(os.listdir(d)):
            if f.endswith(".safetensors"):
                with safe_open(os.path.join(d, f), "pt") as h:
                    for k in h.keys(): self.idx[k] = os.path.join(d, f)
    def get(self, k, dev="cuda"):
        with safe_open(self.idx[k], "pt", device=dev) as h: return h.get_tensor(k)


def exact_spearman(x, y):
    """Spearman rho with an exact two-sided permutation p-value (for n = 6 blocks)."""
    rho = spearmanr(x, y)[0]
    perms = [spearmanr(x, p)[0] for p in itertools.permutations(y)]
    return float(rho), float(np.mean(np.abs(perms) >= abs(rho) - 1e-12))


# ---------------- compat ----------------
MODELS_SCANNED = {
    "base3B": "Qwen/Qwen2.5-3B", "inst3B": "Qwen/Qwen2.5-3B-Instruct",
    "coder": BASE_ID, "coderInst": CODE_ID, "zero9": str(TR_DIR),
}
PAIRS = [("inst3B", "base3B"), ("coderInst", "coder"), ("coder", "base3B"), ("coderInst", "inst3B"), ("coderInst", "base3B"),
         ("zero9", "coder"), ("zero9", "coderInst")]
SAMPLED = ([f"model.layers.{l}.{s}.weight" for l in (2, 10, 20, 30) for s in ("mlp.up_proj", "self_attn.q_proj", "mlp.down_proj")]
           + ["model.embed_tokens.weight"])


def relative_distance(a, b):
    errs = []
    for k in SAMPLED:
        x, y = a.get(k, "cpu").float(), b.get(k, "cpu").float()
        errs.append(((x - y).norm() / y.norm()).item())
    return sum(errs) / len(errs)


def compat(a):
    # --tr-only skips the pairs that need Qwen2.5-3B (not cached locally); existing entries of results/compat_scan.json are kept.
    pairs = [p for p in PAIRS if not a.tr_only or "zero9" in p]
    path = RESULTS / "compat_scan.json"
    out = json.load(open(path)) if path.exists() else {}
    weights = {name: Lazy(MODELS_SCANNED[name]) for name in {n for p in pairs for n in p}}
    for x, y in pairs:
        out[f"{x} - {y}"] = relative_distance(weights[x], weights[y])
        print(f"||{x} - {y}|| / ||{y}|| = {out[f'{x} - {y}']:.4f}", flush=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)


# ---------------- scr ----------------
def scr(args=None):
    t0, tc, tt = Lazy(BASE_ID), Lazy(CODE_ID), Lazy(str(TR_DIR))
    rows = []
    for l in range(36):
        for blk, mods in (("attention", ATTN), ("mlp", MLP)):
            for m in mods:
                sub = "self_attn" if blk == "attention" else "mlp"
                k = f"model.layers.{l}.{sub}.{m}.weight"
                w0 = t0.get(k).float()
                tau_c = tc.get(k).float() - w0; tau_t = tt.get(k).float() - w0
                sa, sb = torch.sign(tau_c), torch.sign(tau_t)
                both = (sa != 0) & (sb != 0)
                n = tau_c.numel()
                rows.append(dict(layer=l, block=blk, module=m, numel=n,
                    scr=(sa != sb).float().mean().item(),
                    scr_nonzero=((sa != sb) & both).sum().item() / max(both.sum().item(), 1),
                    cosine=torch.nn.functional.cosine_similarity(tau_c.flatten(), tau_t.flatten(), dim=0).item(),
                    norm_code=tau_c.norm().item(), norm_tr=tau_t.norm().item()))
        print(f"layer {l} done", flush=True)
    df = pd.DataFrame(rows); RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "scr_analysis.csv", index=False)
    # block-level aggregates (numel-weighted)
    agg = df.groupby("block").apply(lambda g: pd.Series(dict(
        scr=np.average(g.scr, weights=g.numel), scr_nonzero=np.average(g.scr_nonzero, weights=g.numel),
        cosine=np.average(g.cosine, weights=g.numel))), include_groups=False)
    agg.to_csv(RESULTS / "scr_block_summary.csv"); print(agg)
    # heatmaps
    order = ATTN + MLP
    sns.set_theme(style="white", context="paper", font_scale=1.1)
    fig, axs = plt.subplots(1, 2, figsize=(13, 11), gridspec_kw=dict(wspace=0.25))
    for ax, col, ttl, cm, kw in ((axs[0], "scr", "Sign Conflict Rate (SCR)", "rocket_r", {}),
                                 (axs[1], "cosine", "Cosine similarity", "vlag", dict(center=0))):
        pv = df.pivot(index="layer", columns="module", values=col)[order]
        sns.heatmap(pv, ax=ax, cmap=cm, annot=False, linewidths=.3, linecolor="white",
                    cbar_kws=dict(label=ttl, shrink=.7), **kw)
        ax.axvline(4, color="black", lw=2); ax.set_title(ttl); ax.set_xlabel("Module  (left: attention | right: MLP)"); ax.set_ylabel("Transformer layer")
        ax.set_xticklabels(order, rotation=45, ha="right")
    fig.suptitle(r"Layer-wise Sign Conflict Rate Heatmap: $\tau_{code}$ vs $\tau_{TR}$ ($\theta_0$ = " + BASE_ID.split("/")[-1] + ", 36 layers)", y=0.93, fontsize=14)
    fig.savefig(RESULTS / "scr_heatmap.png", dpi=300, bbox_inches="tight"); print("saved heatmap")


# ---------------- corr: SCR vs w* ----------------
def corr(args):
    T = f"_{args.tag}" if args.tag else ""                    # "" = M2, "n" = M2n
    scr = pd.read_csv(RESULTS / "scr_analysis.csv"); w = np.array(json.load(open(RESULTS / f"evo_best{T}.json"))["w"]); nb = len(w); L = N_LAYERS // nb
    scr["blk"] = scr.layer // L
    wavg = lambda g, c: np.average(g[c], weights=g.numel)

    def series(block, col):
        d = scr if block is None else scr[scr.block == block]
        return np.array([wavg(d[d.blk == b], col) for b in range(nb)])

    S = {"SCR (all)": series(None, "scr"), "SCR (attention)": series("attention", "scr"), "SCR (mlp)": series("mlp", "scr"), "cosine (all)": series(None, "cosine")}
    corr = {k: dict(zip(("spearman_rho", "p_exact"), exact_spearman(w, v))) for k, v in S.items()}
    corr["w_star"] = w.tolist(); corr["block_layers"] = [f"{b*L}-{b*L+L-1}" for b in range(nb)]; corr["scr_by_block"] = {k: v.tolist() for k, v in S.items()}
    corr["note"] = "n=6 blocks: low power; |rho| >= 0.886 required for exact two-sided p < 0.05."
    json.dump(corr, open(RESULTS / f"scr_vs_evo{T}.json", "w"), indent=1)

    sns.set_theme(style="white", context="paper", font_scale=1.1); names = corr["block_layers"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[3, 2, 3.5], wspace=0.35))
    H = pd.DataFrame({"attention": S["SCR (attention)"], "mlp": S["SCR (mlp)"]}, index=names)
    sns.heatmap(H, ax=axs[0], annot=True, fmt=".3f", cmap="rocket_r", cbar_kws=dict(label="Sign Conflict Rate")); axs[0].set_ylabel("Layer block"); axs[0].set_title("SCR per block")
    axs[1].barh(np.arange(nb), w, color=plt.cm.coolwarm(w), edgecolor="k"); axs[1].set_yticks(np.arange(nb), names); axs[1].invert_yaxis(); axs[1].axvline(.5, color="gray", ls="--"); axs[1].set_xlim(0, 1)
    axs[1].set_title("Evolved $w^*_b$\n(1 = code, 0 = Turkish)")

    for k, c in (("SCR (attention)", "tab:orange"), ("SCR (mlp)", "tab:blue")):
        v = S[k]; axs[2].plot((v - v.mean()) / v.std(), np.arange(nb), "o-", color=c, label=f"{k}, rho={corr[k]['spearman_rho']:.2f} (p={corr[k]['p_exact']:.2f})")

    axs[2].plot((w - w.mean()) / w.std(), np.arange(nb), "s-", color="k", lw=2, label="$w^*$ (z-score)"); axs[2].set_yticks(np.arange(nb), names); axs[2].invert_yaxis()
    axs[2].legend(loc="upper center", bbox_to_anchor=(.5, -.12), fontsize=8, frameon=False); axs[2].set_title("z-scored depth profiles")
    LABEL = {"": "M2", "_n": "M2n, search coordinate; $w_{eff} = w^{0.396}$, same ranks"}.get(T, T.lstrip("_"))
    fig.suptitle("Block-wise sign conflict vs. CMA-ES chromosome $w^*$ (6 blocks, " + LABEL + ")", y=1.1); fig.savefig(RESULTS / f"scr_vs_evo{T}.png", dpi=300, bbox_inches="tight")
    print(pd.DataFrame({"block": names, "w*": w.round(3), **{k: v.round(4) for k, v in S.items()}}).to_string(index=False))
    print({k: corr[k] for k in S})


# ---------------- delta ----------------
def top_energy(d):
    """Share of the squared Frobenius norm held by the RANK largest singular values (falls back to the CPU on CUDA OOM)."""
    try:
        s = torch.linalg.svdvals(d)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        s = torch.linalg.svdvals(d.cpu())
    e = s.double() ** 2
    return (e[:RANK].sum() / e.sum()).item()


def tensor_stats(base, tr, svd):
    d = tr - base
    nd, nb, nt = (x.double().norm().item() for x in (d, base, tr))
    row = dict(numel=base.numel(), norm_delta=nd, norm_inst=nb, rdm=nd / nb,
               sdr=(torch.sign(tr) != torch.sign(base)).double().mean().item(),
               cos_delta=(d.double() * base.double()).sum().item() / max(nd * nb, 1e-30),
               cos_tr=(tr.double() * base.double()).sum().item() / (nt * nb))
    if svd:
        row["top128_energy"] = top_energy(d)
    return row


def per_layer(df):
    """Aggregate the projections of each layer: norms combine in quadrature, SDR and cosines are weighted by parameter count."""
    out = []
    for l, g in df.groupby("layer"):
        nd, nb = np.sqrt((g.norm_delta ** 2).sum()), np.sqrt((g.norm_inst ** 2).sum())
        row = dict(layer=l, block=l // (N_LAYERS // N_BLOCKS), norm_delta=nd, rdm=nd / nb)
        for c in ("sdr", "cos_delta", "cos_tr"):
            row[c] = np.average(g[c], weights=g.numel)
        out.append(row)
    return pd.DataFrame(out)


def correlate(df, recipes):
    res = {"note": f"n = {N_BLOCKS} blocks, exact two-sided permutation p; |rho| >= 0.886 is needed for p < 0.05. No multiple-testing correction."}
    blocks = df.assign(blk=df.layer // (N_LAYERS // N_BLOCKS))
    series = {}
    for name, mods in (("sdr_all", MODULES), ("sdr_attention", ATTN), ("sdr_mlp", MLP)):
        sel = blocks[blocks.module.isin(mods)]
        series[name] = [float(np.average(g.sdr, weights=g.numel)) for _, g in sel.groupby("blk")]
    res["sdr_by_block"] = series
    for path in recipes:
        with open(path) as f:
            best = json.load(f)
        alpha = 1 - eff_weight(best["w"], best.get("warp", False))
        res[Path(path).stem] = dict(alpha=alpha.round(6).tolist(),
                                    **{k: dict(zip(("spearman_rho", "p_exact"), exact_spearman(v, alpha))) for k, v in series.items()})
    return res


def delta_heatmap(df, path):
    sns.set_theme(style="white", context="paper", font_scale=1.1)
    panels = (("rdm", r"Relative delta magnitude $\|\delta\|/\|\theta_I\|$"), ("sdr", "Sign disruption rate"), ("cos_delta", r"$\cos(\delta, \theta_I)$"))
    fig, axs = plt.subplots(1, len(panels), figsize=(18, 11), gridspec_kw=dict(wspace=0.2))
    for ax, (col, title) in zip(axs, panels):
        pv = df.pivot(index="layer", columns="module", values=col)[MODULES]
        kw = dict(cmap="vlag", center=0) if col == "cos_delta" else dict(cmap="rocket_r")
        sns.heatmap(pv, ax=ax, linewidths=.3, linecolor="white", cbar_kws=dict(shrink=.6), **kw)
        ax.axvline(len(ATTN), color="black", lw=2)
        for y in range(N_LAYERS // N_BLOCKS, N_LAYERS, N_LAYERS // N_BLOCKS):
            ax.axhline(y, color="black", lw=.8, ls="--")
        ax.set_title(title); ax.set_xlabel("Projection (left: attention | right: MLP)"); ax.set_ylabel("Transformer layer")
        ax.set_xticklabels(MODULES, rotation=45, ha="right")
    fig.suptitle(r"Turkish delta $\delta = \theta_{TR} - \theta_{Instruct}$ per layer (dashed lines: the 6 search blocks)", y=0.93, fontsize=14)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def delta(a):
    base, tr = Lazy(a.base), Lazy(a.tr)
    rows = []
    for l in range(N_LAYERS):
        for group, mods in (("attention", ATTN), ("mlp", MLP)):
            for m in mods:
                k = f"model.layers.{l}.{'self_attn' if group == 'attention' else 'mlp'}.{m}.weight"
                if k not in base.idx or k not in tr.idx:
                    sys.exit(f"tensor {k} is missing in {a.base if k not in base.idx else a.tr}")
                stats = tensor_stats(base.get(k, a.device).float(), tr.get(k, a.device).float(), not a.no_svd)
                rows.append(dict(layer=l, group=group, module=m, **stats))
        print(f"layer {l} done", flush=True)

    df = pd.DataFrame(rows)
    layers = per_layer(df)
    recipes = a.recipes if a.recipes is not None else sorted(RESULTS.glob("evo_best*.json"))
    corr = correlate(df, recipes)
    df.to_csv(RESULTS / "tensor_diagnostics.csv", index=False)
    layers.to_csv(RESULTS / "tensor_diagnostics_layers.csv", index=False)
    with open(RESULTS / "tensor_diagnostics_spearman.json", "w") as f:
        json.dump(corr, f, indent=1)
    delta_heatmap(df, RESULTS / "tensor_diagnostics_heatmap.png")

    print(layers.round(4).to_string(index=False))
    if "top128_energy" in df:
        print(f"top-{RANK} energy share of delta over {len(df)} tensors: min {df.top128_energy.min():.5f}, median {df.top128_energy.median():.5f}")
    print(json.dumps(corr, indent=1))


def gap(a):
    """Is the rank of delta exactly RANK? Singular values RANK-1, RANK and RANK+1 of delta = theta_TR - theta_Instruct for every projection."""
    base, tr = Lazy(a.base), Lazy(a.tr)
    rows = []
    for l in range(N_LAYERS):
        for group, mods in (("self_attn", ATTN), ("mlp", MLP)):
            for m in mods:
                k = f"model.layers.{l}.{group}.{m}.weight"
                d = tr.get(k, a.device).float() - base.get(k, a.device).float()
                try:
                    s = torch.linalg.svdvals(d)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    s = torch.linalg.svdvals(d.cpu())
                s = s.double().cpu()
                rows.append(dict(layer=l, module=m, s128=s[RANK - 1].item(), s129=s[RANK].item(), gap=(s[RANK - 1] / s[RANK]).item(),
                                 gap127=(s[RANK - 2] / s[RANK - 1]).item()))
        print(f"layer {l} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "delta_spectral_gap.csv", index=False)
    print(f"{len(df)} matrices. s{RANK}/s{RANK + 1}: min {df.gap.min():.2f}, median {df.gap.median():.2f}, max {df.gap.max():.2f}; "
          f">= 5 in {(df.gap >= 5).sum()}, >= 2 in {(df.gap >= 2).sum()}.  s{RANK - 1}/s{RANK}: median {df.gap127.median():.2f}, max {df.gap127.max():.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("compat"); p.add_argument("--tr-only", action="store_true"); p.set_defaults(run=compat)
    p = sub.add_parser("scr"); p.set_defaults(run=scr)
    p = sub.add_parser("corr"); p.add_argument("--tag", default=""); p.set_defaults(run=corr)
    p = sub.add_parser("delta")
    p.add_argument("--base", default=CODE_ID, help="theta_Instruct: HF id or local directory")
    p.add_argument("--tr", default=str(TR_DIR), help="theta_TR: HF id or local directory")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-svd", action="store_true", help="skip the singular-value check (much faster on CPU)")
    p.add_argument("--recipes", nargs="*", help="evo_best*.json files to correlate with (default: all in results/)")
    p.set_defaults(run=delta)
    p = sub.add_parser("gap")
    p.add_argument("--base", default=CODE_ID); p.add_argument("--tr", default=str(TR_DIR))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.set_defaults(run=gap)
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
