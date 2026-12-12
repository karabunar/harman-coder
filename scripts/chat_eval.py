#!/usr/bin/env python
"""Post-hoc control: HumanEvalPlus-TR with the chat template instead of raw completion.

All reported numbers decode the models in completion mode (the prompt is continued). B1 and B2 are chat models, so this script asks the same tasks
through the chat template (default system prompt, one user turn with the task, greedy, at most 512 new tokens) and takes the first fenced code block of
the answer that defines a function. The program that is executed is the task prompt, then that code (which redefines the function), then the tests.

Outputs: results/generations/<label>chat_humanevalplus.json (raw answers) and _status.csv, results/chat_control.csv (rates per model) and
results/chat_control_significance.csv (chat vs. completion per model, and the model pairs in chat mode). Resumable."""
import sys, os, re, json, argparse
sys.path.insert(0, os.path.dirname(__file__))
from eval_lib import *
import numpy as np, pandas as pd

INSTRUCTION = "Aşağıdaki Python fonksiyonunu tamamla. Yalnızca kodu, tek bir ```python bloğu içinde ver.\n\n```python\n{prompt}\n```"
FENCE = re.compile(r"```[a-zA-Z]*\n(.*?)(?:```|\Z)", re.S)
GENERATIONS = RESULTS / "generations"


def extract_code(answer):
    """First fenced block that defines a function; without such a block, the whole answer."""
    blocks = FENCE.findall(answer)
    return next((b for b in blocks if "def " in b), blocks[0] if blocks else answer)


def paired(a, b, name_a, name_b, idx):
    d = a - b
    lo, hi = np.percentile(d[idx].mean(1) * 100, [2.5, 97.5])
    from evaluate_code import mcnemar_exact
    x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return dict(a=name_a, b=name_b, pass_a=100 * a.mean(), pass_b=100 * b.mean(), diff=100 * d.mean(), ci_lo=lo, ci_hi=hi,
                a_only=x, b_only=y, mcnemar_p=mcnemar_exact(x, y))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    labels = a.models.split(",")
    HE = humanevalplus_tr()
    passed, rows = {}, []
    for lab in labels:
        cache = GENERATIONS / f"{lab}chat_humanevalplus.json"
        if not cache.exists():
            from gen_utils import load, generate, free
            tok, model = load(MODELS[lab][1])
            prompts = [tok.apply_chat_template([dict(role="user", content=INSTRUCTION.format(prompt=t["prompt"].rstrip()))], tokenize=False,
                                               add_generation_prompt=True) for t in HE]
            out = generate(tok, model, prompts, 512, 16, None, f"{lab}:chat")
            with open(cache, "w") as f:
                json.dump(out, f, ensure_ascii=False)
            free(model)
        with open(cache) as f:
            answers = json.load(f)
        res = run_many(humanevalplus_programs(HE, ["\n" + extract_code(x) for x in answers], stops=()))
        pd.DataFrame([dict(task_id=t["task_id"], status=s, detail=d) for t, (s, d) in zip(HE, res)]).to_csv(
            GENERATIONS / f"{lab}chat_humanevalplus_status.csv", index=False)
        rows.append(dict(label=lab, mode="chat", **rates([s for s, _ in res])))
        print(rows[-1], flush=True)
        passed[lab] = np.array([s == "passed" for s, _ in res], int)
    pd.DataFrame(rows).to_csv(RESULTS / "chat_control.csv", index=False)

    idx = np.random.default_rng(0).integers(0, len(HE), (10000, len(HE)))
    order = [t["task_id"] for t in HE]
    completion = lambda lab: (pd.read_csv(GENERATIONS / f"{lab}_humanevalplus_status.csv").set_index("task_id").loc[order].status == "passed").values.astype(int)
    tests = [paired(passed[l], completion(l), f"{l} chat", f"{l} completion", idx) for l in labels]
    tests += [paired(passed[x], passed[y], f"{x} chat", f"{y} chat", idx) for i, x in enumerate(labels) for y in labels[i + 1:]]
    df = pd.DataFrame(tests)
    df.to_csv(RESULTS / "chat_control_significance.csv", index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
