#!/usr/bin/env python
"""Explicit real-weight LayerMerger check from the executed notebook (CUDA/BF16).

This script never searches or downloads. References are read one tensor at a
time; omitted tied aliases must share a storage pointer with a verified tensor.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path

from common import MERGED, RESULTS, TR_DIR
from evaluate_language import atomic_write

TOLERANCE = 0.01


def tensor_errors(current, shards, device, torch, safe_open):
    errors, seen = [], set()
    for shard in shards:
        with safe_open(str(shard), framework='pt', device='cpu') as reference:
            for key in reference.keys():
                if key not in current or key in seen:
                    raise ValueError(f'Unexpected/duplicate reference tensor: {key}')
                with torch.no_grad():
                    expected = reference.get_tensor(key).to(device=device, dtype=torch.float32)
                    actual = current[key].float()
                    if expected.shape != actual.shape:
                        raise ValueError(f'Shape mismatch: {key}')
                    error = ((actual - expected).norm() / (expected.norm() + 1e-12)).item()
                    if not math.isfinite(error):
                        raise ValueError(f'Nonfinite tensor error: {key}')
                    errors.append(error)
                    seen.add(key)
                    del expected, actual
    if not errors:
        raise ValueError('No checkpoint tensors')
    for key in set(current) - seen:
        if not any(current[key].data_ptr() == current[k].data_ptr() for k in seen):
            raise ValueError(f'Unverified tensor: {key}')
    return errors


def verify(output):
    if output.exists():
        raise FileExistsError(f'Verification report exists: {output}')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    from prepare_language_models import require_bf16_cuda, usable
    require_bf16_cuda()
    import torch
    from safetensors import safe_open
    from gen_utils import load
    from block_merge import LayerMerger
    report = []
    for label, name, suffix, warp in [('M2', 'evo', '', False), ('M2n', 'evo_n', '_n', True)]:
        usable(TR_DIR)
        usable(MERGED / name)
        weights = json.loads((RESULTS / f'evo_best{suffix}.json').read_text())['w']
        tok = model = merger = current = None
        try:
            tok, model = load(str(TR_DIR))
            merger = LayerMerger(model, warp=warp)
            merger.apply(weights)
            torch.cuda.synchronize()
            current = model.state_dict()
            errors = tensor_errors(current, sorted((MERGED / name).glob('*.safetensors')), model.device, torch, safe_open)
            report.append(dict(model_label=label, n_tensors=len(errors), max_rel_err=max(errors),
                               mean_rel_err=sum(errors) / len(errors), tolerance=TOLERANCE))
            atomic_write(output, json.dumps(report, indent=2) + '\n')
            if max(errors) > TOLERANCE:
                raise ValueError(f'{label}: actual LayerMerger mismatch exceeds {TOLERANCE}')
        finally:
            current = merger = model = tok = None
            gc.collect()
            torch.cuda.empty_cache()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    verify(args.output)


if __name__ == '__main__':
    main()
