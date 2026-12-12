"""Interactive layer map for the demo: one SVG, hover or click a layer to read its numbers (CSS only, no JavaScript, no GPU)."""
import json, sys
from dataclasses import dataclass
from html import escape
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from evo_lib import eff_weight, expand_blocks

MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
WARM, COOL = ("#fdf1ea", "#f47230", "#8a3205"), ("#eef4fd", "#257de0", "#0b2e57")
INK, MUTED = "#0b0b0b", "#52514e"
X0, CW, RH, WIDTH = 96, 23, 21, 940                      # left margin, column width, row height, viewBox width


@dataclass
class Layers:
    alpha: dict        # model -> 36 shares of delta = theta_TR - theta_code
    stats: list        # per layer: module -> {rdm, sdr, top128_energy}
    gain: list         # per block: (length-matched chrF++ change, lo, hi) when delta is added to that block only


def load_layers(root: Path = ROOT) -> Layers:
    res = root / "results"
    alpha = {"B1": [0.0] * 36, "B2": [1.0] * 36}
    for tag, label in (("", "M2"), ("_n", "M2n")):
        j = json.loads((res / f"evo_best{tag}.json").read_text())
        alpha[label] = [float(a) for a in 1 - eff_weight(expand_blocks(j["w"]), j.get("warp", False))]
    t = pd.read_csv(res / "tensor_diagnostics.csv").set_index(["layer", "module"])
    stats = [{m: t.loc[(l, m), ["rdm", "sdr", "top128_energy"]].to_dict() for m in MODULES} for l in range(36)]
    g = pd.read_csv(res / "block_contribution.csv").set_index("variant")
    gain = [tuple(float(v) for v in g.loc[f"block{b}", ["dchrf_lm", "dchrf_lm_lo", "dchrf_lm_hi"]]) for b in range(6)]
    return Layers(alpha, stats, gain)


def ramp(stops: tuple, v: float) -> str:
    """Colour at v in [0, 1] on a light -> mid -> dark ramp."""
    v = min(max(v, 0.0), 1.0) * 2
    i = min(int(v), 1)
    a, b = (tuple(int(c[k:k + 2], 16) for k in (1, 3, 5)) for c in stops[i:i + 2])
    return "#" + "".join(f"{round(x + (y - x) * (v - i)):02x}" for x, y in zip(a, b))


def _text(x, y, s, size=12, fill=INK, anchor="start", weight="normal") -> str:
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>'


def _rect(x, y, w, h, fill, extra="") -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" {extra}/>'


def gain_label(g: tuple) -> str:
    d, lo, hi = g
    return f"{d:+.1f}" + ("*" if lo > 0 or hi < 0 else "")


def _info(m: Layers, l: int, top: int, rdm_max: float) -> str:
    """Detail panel of one layer, drawn below the map."""
    b = l // 6
    out = [_text(0, top, f"Katman {l} · blok {6 * b}–{6 * b + 5}", 15, weight="bold"),
           _text(0, top + 22, "Türkçe güncellemenin payı α:   " + " · ".join(f"{k} {v[l]:.2f}" for k, v in m.alpha.items()), 13),
           _text(0, top + 42, f"Güncelleme yalnız bu bloğa eklenince chrF++ değişimi (uzunluk eşlemeli, doğrulama verisi): {gain_label(m.gain[b])}", 13)]
    heads = (("projeksiyon", 0), ("‖δ‖ / ‖θ_code‖", 110), ("işareti değişen ağırlık", 470), ("δ enerjisi, ilk 128 tekil değer", 660))
    out += [_text(x, top + 68, h, 11, MUTED) for h, x in heads]
    for k, mod in enumerate(MODULES):
        s, y = m.stats[l][mod], top + 88 + 18 * k
        w = 260 * s["rdm"] / rdm_max
        out += [_text(0, y, mod.replace("_proj", "")), _rect(110, y - 10, round(w, 1), 11, COOL[1]),
                _text(round(116 + w, 1), y, f"{s['rdm']:.4f}"), _text(470, y, f"%{100 * s['sdr']:.2f}"),
                _text(660, y, f"%{100 * s['top128_energy']:.2f}")]
    return '<g class="info">' + "".join(out) + "</g>"


def render(m: Layers) -> str:
    rdm_max = max(s[mod]["rdm"] for s in m.stats for mod in MODULES)
    a_top, g_top = 22, 22 + RH * len(m.alpha) + 26
    c_top = g_top + RH + 26
    axis = c_top + RH * len(MODULES) + 14
    info_top = axis + 42
    height = info_top + 88 + 18 * len(MODULES)
    base = [_text(0, 13, "(a) Her katmanda Türkçe güncellemenin payı α", 12, weight="bold"),
            _text(0, g_top - 8, "(b) Güncelleme tek bloğa eklenince chrF++ değişimi (uzunluk eşlemeli; doğrulama; * %95 GA sıfırı içermiyor)", 12, weight="bold"),
            _text(0, c_top - 8, "(c) Güncellemenin göreli büyüklüğü ‖δ‖ / ‖θ_code‖", 12, weight="bold")]
    for r, (name, vals) in enumerate(m.alpha.items()):
        y = a_top + RH * r
        base.append(_text(X0 - 8, y + 15, name, anchor="end"))
        for b in range(6):
            v = vals[6 * b]
            base.append(_rect(X0 + 6 * b * CW, y, 6 * CW - 2, RH - 2, ramp(WARM, v)))
            base.append(_text(X0 + (6 * b + 3) * CW, y + 14, f"{v:.2f}", 11, "#fff" if v > 0.55 else INK, "middle"))
    top_gain = max(max(abs(g[0]) for g in m.gain), 1)
    base.append(_text(X0 - 8, g_top + 15, "tek blok", anchor="end"))
    for b, g in enumerate(m.gain):
        v = max(g[0], 0) / top_gain
        base.append(_rect(X0 + 6 * b * CW, g_top, 6 * CW - 2, RH - 2, ramp(COOL, 0.75 * v)))
        base.append(_text(X0 + (6 * b + 3) * CW, g_top + 14, gain_label(g), 11, "#fff" if v > 0.6 else INK, "middle"))
    for r, mod in enumerate(MODULES):
        y = c_top + RH * r
        base.append(_text(X0 - 8, y + 15, mod.replace("_proj", ""), anchor="end"))
        base += [_rect(X0 + l * CW, y, CW - 1, RH - 1, ramp(COOL, m.stats[l][mod]["rdm"] / rdm_max)) for l in range(36)]
    base += [_text(X0 + l * CW + CW // 2, axis, str(l), 10, MUTED, "middle") for l in range(36)]
    base.append(_text(X0 + 18 * CW, axis + 16, "transformer katmanı", 11, MUTED, "middle"))
    spans = ((a_top, RH * len(m.alpha)), (g_top, RH), (c_top, RH * len(MODULES)))          # separators skip the row titles
    base += [_rect(X0 + 6 * b * CW - 2, y, 2, h, INK) for b in range(1, 6) for y, h in spans]
    cols = []
    for l in range(36):
        hit = _rect(X0 + l * CW, a_top - 2, CW - 1, axis + 6 - a_top, "transparent", 'class="hit"')
        cols.append(f'<g class="col" tabindex="0" data-layer="{l}">{hit}{_info(m, l, info_top, rdm_max)}</g>')
    hint = f'<g class="hint">{_text(0, info_top, "Ayrıntı için bir katmanın üzerine gelin (tıklarsanız seçili kalır).", 13, MUTED)}</g>'
    css = (".lm{background:#fff;border-radius:8px;padding:14px;overflow-x:auto}.lm svg{width:100%;min-width:760px;font-family:sans-serif}"
           ".lm .info{visibility:hidden;pointer-events:none}.lm .col{cursor:pointer;outline:none}.lm .hit{pointer-events:all}"
           ".lm .col:focus .info{visibility:visible}.lm .col:focus .hit{stroke:#0b0b0b;stroke-width:2}"
           ".lm svg:has(.col:hover) .col:focus .info{visibility:hidden}.lm svg:has(.col:hover) .col:hover .info{visibility:visible}"
           ".lm .col:hover .hit{stroke:#0b0b0b;stroke-width:2}.lm svg:has(.col:hover) .hint,.lm svg:has(.col:focus) .hint{display:none}")
    return f'<div class="lm"><style>{css}</style><svg viewBox="0 0 {WIDTH} {height}">{"".join(base)}{hint}{"".join(cols)}</svg></div>'
