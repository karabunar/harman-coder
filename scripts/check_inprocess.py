#!/usr/bin/env python
"""Noise check for the search fitness: score each champion merged in process (block-wise interpolation of the two parents, computed in float32
and in bf16) on its validation splits. Compare with the values logged by the search and with `evo_search.py rescore` (the MergeKit-built model).
The three sets of weights differ only at the level of bf16 rounding. Output: results/evo_inprocess.json"""
import sys, os, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from evo_lib import *
from evo_lib import _state_dict
from evo_search import candidate_fitness
from eval_lib import mbpp_tr_val, mlsum
from gen_utils import load
tr, code = _state_dict(str(TR_DIR)), _state_dict(CODE_ID)
tok, model = load(str(TR_DIR))
def apply(w, warp, mode):
    e = eff_weight(expand_blocks(w), warp); other = non_layer_weight(e, warp)
    with torch.no_grad():
        for k, p in model.named_parameters():
            m = LAYER_RE.search(k); wt = float(e[int(m.group(1))]) if m else other
            if mode == 'f32': p.copy_(torch.lerp(tr[k].float(), code[k].float(), wt))
            else: p.copy_(torch.lerp(tr[k].to(p.device), code[k].to(p.device), wt))   # bf16 arithmetic
out = []
for tag, warp, splits in (('', False, [(15,0)]), ('_n', True, [(50,0),(40,50)])):
    w = json.load(open(RESULTS/f'evo_best{tag}.json'))['w']
    for mode in ('f32','bf16'):
        apply(w, warp, mode)
        for n, start in splits:
            F, m = candidate_fitness(tok, model, mbpp_tr_val(n,start), mlsum('validation',n,start))
            out.append(dict(model=tag or 'M2', arithmetic=mode, n=n, start=start, fitness=F, **m))
            print(out[-1], flush=True)
with open(RESULTS / 'evo_inprocess.json', 'w') as f:
    json.dump(out, f, indent=1)
