"""Interface of the 6-block weight merging function used by the CMA-ES loop (evo_search.py search / rerank).

The implementation is not part of this repository; this stub only fixes the contract the search relies on. Until it is replaced, evo_search.py search / rerank stop here.

    merger = LayerMerger(model, warp=False)   # model: the causal LM on the GPU (loaded from theta_TR), merged in place
    merger.apply(w)                           # w: 6 block weights in [0, 1]. Afterwards every tensor of layer l equals
                                              #   e_l * theta_code + (1 - e_l) * theta_TR,  e = evo_lib.eff_weight(evo_lib.expand_blocks(w), warp),
                                              # and tensors outside the layers use evo_lib.non_layer_weight(e, warp).

evo_lib.write_recipe writes the same mapping as a MergeKit recipe, and evo_search.py verify checks the built model against it.
"""


class LayerMerger:
    def __init__(self, model, warp=False):
        raise NotImplementedError("6-block weight merging function: not in this repository (see block_merge.py docstring)")

    def apply(self, w):
        raise NotImplementedError
