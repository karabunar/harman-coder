"""Implementation of the 6-block weight merging function used by
the CMA-ES loop (evo_search.py search / rerank).

Usage:
    merger = LayerMerger(model, warp=False)
    merger.apply(w)

The causal LM is initially loaded from theta_TR and merged in place.

w contains 6 block weights in [0, 1]. After applying the merge,
every tensor of layer l equals:

    e_l * theta_code + (1 - e_l) * theta_TR

where:
    e = evo_lib.eff_weight(evo_lib.expand_blocks(w), warp)

Tensors outside the transformer layers use:
    evo_lib.non_layer_weight(e, warp)

evo_lib.write_recipe writes the same mapping as a MergeKit recipe,
and evo_search.py verify checks the built model against it.

Both M2 (plain) and M2n (warp) parametrisations are supported.
Original parent weights are preserved on CPU to ensure that
successive merge operations remain independent.
"""
import numpy as np
import torch

from common import CODE_ID, TR_DIR, N_BLOCKS, N_LAYERS
from evo_lib import (
    LAYER_RE, _state_dict, expand_blocks, eff_weight, non_layer_weight,
)


class LayerMerger:
    def __init__(self, model, warp=False):
        self.model = model
        self.warp = warp
        # Immutable CPU checkpoint tensors: never use the previously merged model.
        tr = _state_dict(str(TR_DIR))
        code = _state_dict(CODE_ID)

        # Group shared parameters (e.g. tied embedding and lm_head) once.
        groups = {}
        for name, tensor in model.state_dict(keep_vars=True).items():
            groups.setdefault(id(tensor), []).append((name, tensor))

        self.entries = []
        for aliases in groups.values():
            name, target = aliases[0]
            names = [n for n, _ in aliases]
            tr_key = next((n for n in names if n in tr), None)
            code_key = next((n for n in names if n in code), None)
            if tr_key is None or code_key is None:
                raise KeyError(f"Missing parent weight: {names}")
            a, b = tr[tr_key], code[code_key]
            if a.shape != target.shape or b.shape != target.shape:
                raise ValueError(f"Shape mismatch for {name}")
            if not all(t.is_floating_point() for t in (a, b, target)):
                raise TypeError(f"Expected floating-point tensor: {name}")
            match = LAYER_RE.search(name)
            layer = int(match.group(1)) if match else None
            if layer is not None and not 0 <= layer < N_LAYERS:
                raise ValueError(f"Unexpected layer index: {name}")
            # All aliases must use the same interpolation rule.
            for alias in names[1:]:
                m = LAYER_RE.search(alias)
                other_layer = int(m.group(1)) if m else None
                if other_layer != layer:
                    raise ValueError(f"Incompatible tied tensor: {names}")
            self.entries.append((target, a, b, layer))

    @torch.no_grad()
    def apply(self, w):
        """Merge from the original parents using six code-model weights."""
        w = np.asarray(w, dtype=np.float64)
        if w.shape != (N_BLOCKS,) or not np.isfinite(w).all():
            raise ValueError(f"Expected {N_BLOCKS} finite block weights")
        if np.any((w < 0) | (w > 1)):
            raise ValueError("Block weights must be in [0, 1]")

        per_layer = eff_weight(expand_blocks(w), self.warp)
        other = non_layer_weight(per_layer, self.warp)
        for target, tr, code, layer in self.entries:
            weight = other if layer is None else float(per_layer[layer])
            # FP32 interpolation on the target device; cast only when copying.
            # Move only the current tensor pair, not both full checkpoints.
            a = tr.to(device=target.device, dtype=torch.float32)
            b = code.to(device=target.device, dtype=torch.float32)
            target.copy_(torch.lerp(a, b, weight))
            del a, b
