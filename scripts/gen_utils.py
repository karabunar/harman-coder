import torch, gc, time
from transformers import AutoModelForCausalLM, AutoTokenizer

# Decoding settings forced on every model. Only Coder-Instruct (B1) ships a generation_config.json (repetition_penalty 1.05), so
# without this it would be decoded differently from the other models.
REPETITION_PENALTY = 1.0
EOS_TOKEN_IDS = [151645, 151643]                             # <|im_end|>, <|endoftext|>
OOM_RETRIES = 20                                             # waits of 30 s at batch size 1 before giving up

def default_dtype():
    """bf16 (used for all reported numbers); fp16 on GPUs without native bf16, e.g. a Colab T4."""
    return torch.bfloat16 if not torch.cuda.is_available() or torch.cuda.is_bf16_supported() else torch.float16

def load(path):
    torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=default_dtype(), device_map={"": 0}).eval()
    model.generation_config.repetition_penalty = REPETITION_PENALTY
    model.generation_config.eos_token_id = EOS_TOKEN_IDS
    return tok, model

def free(model):
    del model; gc.collect(); torch.cuda.empty_cache()

@torch.no_grad()
def generate(tok, model, prompts, max_new_tokens=256, bs=16, stop_strings=None, desc="", progress=True):
    """Greedy decoding. Halves the batch size and retries on CUDA OOM (the GPU is shared); at batch size 1 it waits and retries
    at most OOM_RETRIES times. Every change of batch size is printed, because padding can change bf16 outputs slightly."""
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts); s = 0; waits = 0
    it = None
    if progress:
        from tqdm import tqdm; it = tqdm(total=len(prompts), desc=desc)
    while s < len(order):
        idx = order[s:s + bs]
        try:
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
            kw = dict(stop_strings=stop_strings, tokenizer=tok) if stop_strings else {}
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                               pad_token_id=tok.pad_token_id, **kw)
        except torch.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
            if bs == 1:
                waits += 1
                if waits > OOM_RETRIES: raise
                time.sleep(30)
            else:
                print(f"[generate] CUDA OOM at item {s}: batch size {bs} -> {bs // 2}", flush=True)
            bs = max(1, bs // 2); continue
        new = g[:, enc.input_ids.shape[1]:]
        for i, t in zip(idx, tok.batch_decode(new, skip_special_tokens=True)): out[i] = t
        s += len(idx)
        if it: it.update(len(idx))
    return out
