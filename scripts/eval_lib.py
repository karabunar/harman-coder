"""Benchmarks, sandbox and metrics shared by the evolutionary search and the final evaluation.

Test benchmark:  HumanEvalPlus-TR (164 tasks).
Search validation (never used for testing): MBPP-TR (code) and the MLSUM-TR validation split (Turkish summaries).
"""
import sys, os, re, json, ast, subprocess, tempfile, resource
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from concurrent.futures import ThreadPoolExecutor

# Generation is cut at the first of these strings (the model would otherwise keep writing new functions / tests).
CODE_STOPS = ["\nclass ", "\nif __name__", "\nprint(", "\n#", "\nassert ", "\n```", "<|endoftext|>", "\n@"]
HE_STOPS = ["\ndef "] + CODE_STOPS


def truncate(text, stops):
    for s in stops:
        i = text.find(s)
        if i != -1:
            text = text[:i]
    return text


# ---------------- sandbox ----------------
def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))   # 4 GB address space per program
    os.setsid()


def run_program(prog, timeout=10):
    """Run a program in a fresh interpreter. Returns (status, detail), status in
    passed | syntax_error | name_error | assertion_failure | runtime_error | timeout."""
    try:
        ast.parse(prog)
    except (SyntaxError, ValueError) as e:
        return "syntax_error", f"{type(e).__name__}: {e}"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as f:
            f.write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, text=True, timeout=timeout,
                               preexec_fn=_limits, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return "timeout", "timeout"
    if r.returncode == 0:
        return "passed", ""
    last = (r.stderr.strip().splitlines() or ["unknown"])[-1]
    if re.match(r"(Syntax|Indentation|Tab)Error", last):
        kind = "syntax_error"
    elif last.startswith("NameError"):
        kind = "name_error"
    elif last.startswith("AssertionError"):
        kind = "assertion_failure"
    else:
        kind = "runtime_error"
    return kind, last[:300]


def run_many(programs, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(run_program, programs))


def rates(statuses):
    """Percentages of each outcome (pass@1 = share of 'passed'; SER = share of 'syntax_error')."""
    n = len(statuses)
    pct = lambda kind: 100 * sum(s == kind for s in statuses) / n
    return dict(n=n, pass_at_1=pct("passed"), syntax_error_pct=pct("syntax_error"), name_error_pct=pct("name_error"),
                assertion_failure_pct=pct("assertion_failure"), runtime_error_pct=pct("runtime_error"), timeout_pct=pct("timeout"))


# ---------------- HumanEvalPlus-TR (test set) ----------------
# Base assertions (the dataset's `test`) plus the extra EvalPlus inputs, compared with the canonical solution's output.
_PLUS_CHECK = '''
import json as _j, copy as _c, math as _m
_ns = {{}}; exec({ref}, _ns); _ref = _ns[{ep!r}]
def _eq(a, b, atol):
    _num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    if (isinstance(a, float) or isinstance(b, float)) and _num(a) and _num(b):
        return a == b or (atol and _m.isclose(a, b, abs_tol=atol)) or (a != a and b != b) or _m.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(a, (list, tuple)) and type(a) == type(b) and len(a) == len(b):      # floats inside sequences get the same tolerance
        return a == b or all(_eq(x, y, atol) for x, y in zip(a, b))
    return a == b
for _a in _j.loads({inp}):
    _e = _ref(*_c.deepcopy(_a)); _g = {ep}(*_c.deepcopy(_a))
    assert _eq(_g, _e, {atol}), "plus mismatch"
'''
_HE_FIELDS = ("task_id", "prompt", "test", "entry_point", "canonical_solution", "base_input", "plus_input", "atol", "rename_map", "original_entry_point")


def humanevalplus_tr():
    path = BENCH / "humanevalplus_tr.jsonl"
    if not path.exists():
        from datasets import load_dataset
        ds = load_dataset("DogukanUrker/HumanEvalPlus-TR", split="test")
        with open(path, "w") as f:
            for row in ds:
                f.write(json.dumps({k: row[k] for k in _HE_FIELDS}, ensure_ascii=False) + "\n")
    with open(path) as f:
        return [json.loads(line) for line in f]


def humaneval_prompts(tasks):
    return [t["prompt"] for t in tasks]


def _aliases(task):
    """The translation renamed helper functions that are defined in the prompt (poly -> polinom, ...) but the tests still call
    the original names. Alias every original helper name that the test calls (dataset fix for HumanEval/32, 38, 50 - they fail for every model)."""
    rename = json.loads(task["rename_map"]) if task.get("rename_map") else {}
    return "".join(f"\n{old} = {new}" for old, new in rename.items()
                   if old != task["original_entry_point"] and re.search(rf"\b{re.escape(old)}\(", task["test"]))


def humanevalplus_programs(tasks, completions, stops=HE_STOPS):
    """stops: strings at which a completion is cut (pass () for code that is already complete, e.g. extracted from a chat answer)."""
    programs = []
    for t, c in zip(tasks, completions):
        base = t["prompt"] + truncate(c, stops) + "\n" + _aliases(t) + "\n\n" + t["test"] + f"\n\ncheck({t['entry_point']})\n"
        plus = _PLUS_CHECK.format(ref=repr(t["prompt"] + t["canonical_solution"]), ep=t["entry_point"], inp=repr(t["plus_input"]), atol=t["atol"] or 0)
        programs.append(base + plus)
    return programs


# ---------------- MBPP-TR (search validation) ----------------
def mbpp_tr_val(n=40, start=0):
    from datasets import load_dataset
    ds = load_dataset("firatmio/mbpp-tr", split="train").sort("task_id").select(range(start, start + n))
    return [dict(task_id=r["task_id"], text=r["prompt_tr"], tests=r["test_list"], imports=r["test_imports"]) for r in ds]


def mbpp_prompts(tasks):
    return [f'"""\n{t["text"]}\nÖrnek test:\n{t["tests"][0]}\n"""\ndef ' for t in tasks]


def mbpp_programs(tasks, completions):
    return ["\n".join(t["imports"]) + "\ndef " + truncate(c, CODE_STOPS + ["\n\n\n"]) + "\n\n" + "\n".join(t["tests"]) + "\n"
            for t, c in zip(tasks, completions)]


# ---------------- MLSUM-TR (Turkish summarisation: search validation) ----------------
SHOT_SUM = ("Haber: Belediye, şehir merkezine yeni bir park yapılacağını açıkladı. Parkta çocuk oyun alanı ve yürüyüş yolu bulunacak.\n"
            "Özet: Belediye şehir merkezine çocuk oyun alanlı yeni bir park yapacak.\n###\n")   # one-shot example, ends with the '###' stop marker


def mlsum(split, n, start=0):
    from datasets import load_dataset
    ds = load_dataset("gullnihal/mlsum_tr", split=split).select(range(start, start + n))
    return [dict(prompt=SHOT_SUM + "Haber: " + r["text"][:1500] + "\nÖzet:", reference=r["summary"]) for r in ds]


def clean_text(text):
    text = text.split("###")[0].split("\nHaber:")[0].split("\nÖrnek:")[0]
    return re.sub(r"\s+", " ", text).strip()


def chrfpp(hypotheses, references):
    from sacrebleu.metrics import CHRF
    return CHRF(word_order=2).corpus_score(list(hypotheses), [list(references)]).score
