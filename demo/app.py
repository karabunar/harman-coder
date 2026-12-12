"""HumanEvalPlus-TR results explorer: per-task side-by-side view of the four models' generated code and test outcome.
Reads only the cached results in benchmarks/ and results/ (no model loading, no GPU).
Run: .venv/bin/python demo/app.py  ->  http://127.0.0.1:7860"""
import sys, json, re, textwrap
from dataclasses import dataclass
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_lib import truncate, HE_STOPS   # the exact cleaning applied before execution
import layer_map

LABELS = ["B1", "B2", "M2", "M2n"]


@dataclass
class Data:
    tasks: list            # benchmark rows, file order
    code: dict             # label -> truncated completions, aligned with tasks
    status: dict           # label -> [(status, detail)], aligned with tasks
    names: dict            # label -> model description from code_results.csv
    summary: pd.DataFrame
    significance: pd.DataFrame


def load_data(root: Path = ROOT) -> Data:
    with open(root / "benchmarks" / "humanevalplus_tr.jsonl") as f:
        tasks = [json.loads(line) for line in f]
    ids = [t["task_id"] for t in tasks]
    gen = root / "results" / "generations"
    code, status = {}, {}
    for lab in LABELS:
        st = pd.read_csv(gen / f"{lab}_humanevalplus_status.csv", keep_default_na=False)
        outs = json.loads((gen / f"{lab}_humanevalplus.json").read_text())
        if list(st.task_id) != ids or len(outs) != len(ids):
            raise ValueError(f"{lab}: generations are not aligned with the benchmark task order")
        code[lab] = [truncate(o, HE_STOPS) for o in outs]
        status[lab] = list(zip(st.status, st.detail))
    summary = pd.read_csv(root / "results" / "code_results.csv")
    return Data(tasks, code, status, dict(zip(summary.label, summary.model)), summary,
                pd.read_csv(root / "results" / "significance.csv"))


def n_passed(d: Data, label: str) -> int:
    return sum(s == "passed" for s, _ in d.status[label])


def passes(d: Data, i: int) -> int:
    return sum(d.status[lab][i][0] == "passed" for lab in LABELS)


def task_choices(d: Data, only_disagree: bool) -> list:
    out = []
    for i, t in enumerate(d.tasks):
        k = passes(d, i)
        if only_disagree and not 0 < k < len(LABELS):
            continue
        out.append((f"{t['task_id']} · {t['entry_point']} · {k}/{len(LABELS)} geçti", i))
    return out


def header(d: Data, label: str, i: int) -> str:
    s, detail = d.status[label][i]
    if s == "passed":
        return f"{label} ✅ geçti"
    if s == "syntax_error":   # the parser counted lines of prompt + body + tests; renumber to the shown body, clamped to it
        offset = d.tasks[i]["prompt"].count("\n")
        last = len(show_code(d.code[label][i]).rstrip().split("\n"))
        detail = re.sub(r"line (\d+)", lambda m: f"line {min(max(int(m.group(1)) - offset, 1), last)}", detail)
    return f"{label} ❌ {detail or s}"


def show_code(code: str) -> str:
    """Display form: dedented as a whole (gr.Code strips the first line's indentation), or a marker when empty."""
    return textwrap.dedent(code) if code.strip() else "(boş çıktı)"


def task_view(d: Data, i: int) -> tuple:
    t = d.tasks[i]
    return t["prompt"], t["prompt"] + t["canonical_solution"], [(header(d, lab, i), show_code(d.code[lab][i])) for lab in LABELS]


# ---------------- UI ----------------
import gradio as gr

MODES = ["Tümü", "Modeller ayrışıyor"]
FINDINGS = """- İki E-Merge modeli de kodda Türkçe ebeveyn B2'den anlamlı olarak iyi (McNemar p < 0.01).
- Norm dengeli E-Merge (M2n), önerideki E-Merge'in (M2) 7.3 puan önünde (p = 0.004).
- M2n ile kod ebeveyni B1 arasında anlamlı fark yok (p = 1.00); M2, B1'in 6.7 puan gerisinde (p = 0.043; 6 test için Bonferroni düzeltmesi sonrası anlamlı değil)."""


def filter_update(d: Data, mode: str, current: int | None = None) -> gr.Dropdown:
    """New choices for the filter; keeps the selected task if it is still listed, else jumps to the first one."""
    choices = task_choices(d, mode == MODES[1])
    keep = current is not None and any(i == current for _, i in choices)
    return gr.Dropdown(choices=choices, value=current if keep else choices[0][1])


def _summary_table(d: Data) -> pd.DataFrame:
    cols = {"label": "Etiket", "model": "Model", "he_pass_at_1": "pass@1 %", "he_syntax_error_pct": "SER %",
            "he_assertion_failure_pct": "assertion hatası %"}
    return d.summary[list(cols)].rename(columns=cols).round(2)


def _significance_table(d: Data) -> pd.DataFrame:
    s = d.significance
    return pd.DataFrame({"a": s.a, "b": s.b, "fark (pp)": s["diff"].round(2), "%95 GA alt": s.ci_lo.round(2), "%95 GA üst": s.ci_hi.round(2),
                         "McNemar p": [("<0.001" if p < 0.001 else f"{p:.3f}") for p in s.mcnemar_p]})


def build_ui(d: Data) -> gr.Blocks:
    def show(i):
        prompt, ref, panels = task_view(d, int(i))
        return [prompt, ref] + [gr.Code(value=code, label=h) for h, code in panels]

    with gr.Blocks(title="HumanEvalPlus-TR sonuç gezgini") as demo:
        gr.Markdown("# HumanEvalPlus-TR sonuç gezgini\nBir test görevi seçin; dört modelin ürettiği kod (testte çalıştırılan haliyle) ve test sonucu yan yana görünür.\n\n"
                    + " · ".join(d.names[lab] for lab in LABELS))
        with gr.Tab("Görev karşılaştırma"):
            with gr.Row():
                mode = gr.Radio(MODES, value=MODES[0], label="Göster", scale=1)
                task = gr.Dropdown(choices=task_choices(d, False), value=0, label="Görev", scale=3,
                                   allow_custom_value=True)   # the filter swaps the choices; a stale value sent just before the swap must not raise
            prompt = gr.Code(language="python", label="Prompt")
            boxes = []
            for row in (LABELS[:2], LABELS[2:]):
                with gr.Row():
                    boxes += [gr.Code(language="python", label=lab) for lab in row]
            with gr.Accordion("Referans çözüm", open=False):
                ref = gr.Code(language="python", label="Referans çözüm")
            outputs = [prompt, ref, *boxes]
            mode.change(lambda m, t: filter_update(d, m, None if t is None else int(t)), [mode, task], task)
            task.change(show, task, outputs)
            demo.load(lambda: show(0), None, outputs)
        with gr.Tab("Sonuçlar"):
            gr.Dataframe(_summary_table(d), label="HumanEvalPlus-TR (164 görev)", interactive=False)
            gr.Dataframe(_significance_table(d), label="pass@1 farkı: bootstrap %95 GA ve McNemar", interactive=False)
            gr.Markdown(FINDINGS)
        with gr.Tab("Katman haritası"):
            gr.Markdown("Qwen2.5-Coder-3B'nin 36 katmanı, 6 arama bloğu halinde. δ = θ_TR − θ_code (Türkçe güncelleme); birleşik katman = θ_code + α·δ.")
            gr.HTML(layer_map.render(layer_map.load_layers(ROOT)))
    return demo


if __name__ == "__main__":
    build_ui(load_data()).launch()
