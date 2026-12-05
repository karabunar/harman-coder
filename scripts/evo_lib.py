"""Chromosome of the CMA-ES search (6 block weights -> 36 per-layer weights) and the MergeKit recipe writer.
The in-process merge that scores each candidate (LayerMerger) is the 6-block weight merging function, implemented outside this repository: see block_merge.py.

Chromosome w in [0,1]^6: block b covers layers 6b..6b+5, and every tensor of layer l is merged as
    theta_l = w_{l//6} * theta_code + (1 - w_{l//6}) * theta_TR          (w = 1: code specialist, w = 0: Turkish specialist).

Two parametrisations:
  * plain (M2): the weight above is used as is; tensors outside the transformer layers (embeddings, tied lm_head, final norm)
    take the weight of block 0 (this is what MergeKit does for a list-valued weight).
  * warp=True (M2n): w_eff = w ** WARP_GAMMA keeps the end points (0 -> B2, 1 -> B1) but maps the search coordinate 0.5 to
    EQUAL_NORM_W = 0.76. The value comes from the norm ratio ~3.1 of the Turkish and code task vectors relative to Coder-3B. theta_TR is
    however an update of theta_code (see README, Model lineage), so the effect is simply a smaller share 1 - w_eff of
    delta = theta_TR - theta_code. The non-layer tensors are pinned to 0.76 instead of being tied to block 0.
"""
import sys, os, re, glob
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import torch, numpy as np
from safetensors.torch import load_file
from huggingface_hub import snapshot_download

LAYER_RE = re.compile(r"model\.layers\.(\d+)\.")
EQUAL_NORM_W = 0.76                                          # = r / (1 + r) with r = ||tau_TR|| / ||tau_code|| ~ 3.1
WARP_GAMMA = float(np.log(EQUAL_NORM_W) / np.log(0.5))       # 0.396
NONLAYER_FILTERS = ["embed_tokens", "model.norm"]            # MergeKit tensor-name filters for the non-layer tensors


def _state_dict(path):
    """All safetensors of a local directory or HF repo id, loaded on CPU."""
    d = path if os.path.isdir(path) else snapshot_download(path, allow_patterns=["*.json", "*.safetensors"])
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        out.update(load_file(f, device="cpu"))
    return out


def eff_weight(w, warp):
    w = np.clip(np.asarray(w, dtype=np.float64), 0, 1)
    return w ** WARP_GAMMA if warp else w


def expand_blocks(w):
    """6 block weights -> 36 per-layer weights (a length-36 input is returned unchanged)."""
    w = np.asarray(w, dtype=np.float64)
    return w if len(w) == N_LAYERS else np.repeat(w, N_LAYERS // len(w))


def non_layer_weight(layer_weights, warp):
    return float(eff_weight(0.5, True)) if warp else float(layer_weights[0])


def write_recipe(w, path, warp=False):
    """MergeKit `linear` recipe with 36 per-layer weights (run with mergekit-yaml from the project root: theta_TR is written as a path
    relative to it). With warp=True the non-layer tensors are pinned through `filter:` entries to the equal-norm weight."""
    per_layer = eff_weight(expand_blocks(w), warp)
    w_other = non_layer_weight(per_layer, warp)
    as_list = lambda v: "[" + ", ".join(f"{x:.6f}" for x in v) + "]"

    def weight_block(values, other):
        if not warp:
            return f"      weight: {as_list(values)}\n"
        pinned = "".join(f"        - filter: {f}\n          value: {other:.6f}\n" for f in NONLAYER_FILTERS)
        return "      weight:\n" + pinned + f"        - value: {as_list(values)}\n"

    text = ("# Evo-Merge champion: per-layer weight of theta_code (1 - w for theta_TR)\nmerge_method: linear\nmodels:\n"
            f"  - model: {CODE_ID}\n    parameters:\n{weight_block(per_layer, w_other)}"
            f"  - model: {TR_DIR.relative_to(ROOT)}\n    parameters:\n{weight_block(1 - per_layer, 1 - w_other)}dtype: bfloat16\n")
    with open(path, "w") as f:
        f.write(text)
