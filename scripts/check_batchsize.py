#!/usr/bin/env python
"""Noise check for the search fitness, part 2: the same weights scored with different generation batch sizes.
Each champion is merged in process and scored on its search split with batch sizes 20 (the one used by the search), 10, 5 and 1. Padding changes
bf16 activations slightly, which can flip greedy outputs; gen_utils.generate halves the batch size on CUDA OOM, so a search on a shared GPU may
have scored candidates at different batch sizes. Output: results/evo_batchsize.json"""
import sys, os, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from evo_lib import *
from evo_lib import _state_dict
from eval_lib import *
from gen_utils import load, generate
tr, code = _state_dict(str(TR_DIR)), _state_dict(CODE_ID)
tok, model = load(str(TR_DIR))
def apply(w, warp):
    e = eff_weight(expand_blocks(w), warp); other = non_layer_weight(e, warp)
    with torch.no_grad():
        for k, p in model.named_parameters():
            m = LAYER_RE.search(k); p.copy_(torch.lerp(tr[k].float(), code[k].float(), float(e[int(m.group(1))]) if m else other))
out=[]
for tag, warp, n in (('_n', True, 50), ('', False, 15)):
    apply(json.load(open(RESULTS/f'evo_best{tag}.json'))['w'], warp)
    tasks, items = mbpp_tr_val(n, 0), mlsum('validation', n, 0)
    for bs in (20, 10, 5, 1):
        comp = generate(tok, model, mbpp_prompts(tasks), 256, bs=bs, stop_strings=CODE_STOPS, progress=False)
        st = [s for s,_ in run_many(mbpp_programs(tasks, comp))]
        summ = generate(tok, model, [t['prompt'] for t in items], 80, bs=bs, stop_strings=['###'], progress=False)
        r = dict(model=tag or 'M2', bs=bs, pass1=100*np.mean([s=='passed' for s in st]), ser=100*np.mean([s=='syntax_error' for s in st]),
                 chrf=chrfpp([clean_text(s) for s in summ], [t['reference'] for t in items]), passed=[i for i,s in enumerate(st) if s=='passed'])
        r['fitness']=0.6*r['pass1']+0.4*r['chrf']-0.2*r['ser']; out.append(r); print(json.dumps(r), flush=True)
with open(RESULTS / 'evo_batchsize.json', 'w') as f:
    json.dump(out, f, indent=1)
