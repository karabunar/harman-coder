"""CPU-only tests; no downloads or real checkpoints needed."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import block_merge as bm


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(36)])
        self.model.embed_tokens = nn.Embedding(3, 2)
        self.model.norm = nn.LayerNorm(2)
        self.lm_head = nn.Linear(2, 3, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight


@pytest.fixture
def parents(monkeypatch):
    model = TinyLM()
    tr = {n: torch.full_like(t, 2) for n, t in model.state_dict().items()}
    code = {n: torch.full_like(t, 10) for n, t in model.state_dict().items()}
    # Safetensors can omit the duplicated lm_head key for tied weights.
    del tr['lm_head.weight'], code['lm_head.weight']
    model.load_state_dict({**tr, 'lm_head.weight': tr['model.embed_tokens.weight']})
    monkeypatch.setattr(bm, '_state_dict', lambda p: code if p == bm.CODE_ID else tr)
    return model, tr, code


def assert_value(tensor, weight):
    torch.testing.assert_close(tensor, torch.full_like(tensor, 2 + 8 * weight))


@pytest.mark.parametrize('w', [0., 0.5, 1.])
def test_uniform(parents, w):
    model, _, _ = parents
    bm.LayerMerger(model).apply([w] * 6)
    for tensor in model.state_dict().values():
        assert_value(tensor, w)


def test_blocks_and_repeat(parents):
    model, tr, code = parents
    merger = bm.LayerMerger(model)
    w = np.linspace(0, 1, 6)
    merger.apply(w)
    first = {n: t.clone() for n, t in model.state_dict().items()}
    for i, layer in enumerate(model.model.layers):
        for p in layer.parameters():
            assert_value(p, w[i // 6])
    assert_value(model.model.embed_tokens.weight, w[0])
    assert_value(model.model.norm.weight, w[0])
    assert model.lm_head.weight is model.model.embed_tokens.weight
    merger.apply([1.] * 6)
    merger.apply(w)
    for n, t in model.state_dict().items():
        torch.testing.assert_close(t, first[n])
    for t in tr.values():
        assert_value(t, 0.)
    for t in code.values():
        assert_value(t, 1.)


@pytest.mark.parametrize('w', [0., 0.5, 1.])
def test_warp(parents, w):
    model, _, _ = parents
    bm.LayerMerger(model, warp=True).apply([w] * 6)
    expected = 0.76 if w == 0.5 else w
    for layer in model.model.layers:
        assert_value(layer.weight, expected)
    assert_value(model.model.embed_tokens.weight, 0.76)
    assert_value(model.model.norm.weight, 0.76)
    assert_value(model.lm_head.weight, 0.76)


@pytest.mark.parametrize('w', [[0.5]*5, [1.1]*6, [float('nan')]*6])
def test_invalid_weights(parents, w):
    model, _, _ = parents
    merger = bm.LayerMerger(model)
    with pytest.raises(ValueError):
        merger.apply(w)
    for p in model.parameters():
        assert_value(p, 0.)


def test_shape_mismatch(parents):
    model, _, code = parents
    code['model.layers.0.weight'] = torch.zeros(3, 2)
    with pytest.raises(ValueError, match='Shape mismatch'):
        bm.LayerMerger(model)
