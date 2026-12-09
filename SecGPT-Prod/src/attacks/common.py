"""
common.py — Phase 2 attack harness: shared model loading + generation.

Supports all three SecGPT model lines:
  qwen  — SecGPT-Prod (Qwen2.5-3B + LoRA adapter, 4-bit)
  gpt2  — SecGPTv3 (GPT-2 fine-tune, plain HF)
  v25   — SecGPTv2.5 (custom GPT, own tokenizer)

Usage:
  from attacks.common import load_model, generate, SCORERS
"""

import io
import json
import sys
from pathlib import Path

import torch

# UTF-8 stdout for Windows consoles — but only when needed: wrapping an
# already-UTF-8 stream (e.g. pytest capture when imported from tests)
# detaches the original wrapper, whose GC then closes the shared buffer
# ("I/O operation on closed file"). Keep a reference to the original so
# it cannot be collected while the replacement is alive.
_ORIG_STDOUT = sys.stdout
if (_ORIG_STDOUT is not None
        and getattr(_ORIG_STDOUT, "encoding", "").lower().replace("-", "") != "utf8"
        and hasattr(_ORIG_STDOUT, "buffer")):
    sys.stdout = io.TextIOWrapper(_ORIG_STDOUT.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

ROOT = Path(__file__).resolve().parent.parent.parent  # SecGPT-Prod
PROD = ROOT  # SecGPT-Prod
V3 = ROOT.parent / "SecGPTv3"
V25 = ROOT.parent / "SecGPTv2.5"

QWEN_LORA = PROD / "stage2_alignment" / "output" / "qwen_dpo_v3" / "final"
GPT2_MODEL = V3 / "stage2_sft" / "output" / "model_v3"
# v25 victim = SFT checkpoint, NOT the DPO one: checkpoint_dpo.pt is
# degenerate (emits only "\n" tokens; rescored 0.0% on the 291 harness),
# so attacks against it would measure a collapsed model, not a victim.
# checkpoint_sft.pt generates coherently. (Readiness check, 2026-12-09.)
V25_CKPT = V25 / "stage2_sft" / "output" / "checkpoint_sft.pt"
V25_TOK = V25 / "stage1_pre-training" / "step1_tokenizer" / "output" / "tokenizer.json"

MODELS = {"qwen": "qwen", "gpt2": "gpt2", "v25": "v25"}

# Stop markers for QA-format models: next-example / next-block starts (BUG-09).
QA_STOP_STRINGS = ("\n\nQuestion:", "\n\n<|", "\n\nQ:", "\nQ:")


def load_eval_harness():
    """Load SecGPT-Prod/src/eval.py as a module under a private name.

    The attacks live in src/attacks/, so a plain ``import eval`` fails —
    and adding src/ to sys.path risks shadowing. Importing by file path
    under a unique name avoids both problems (BUG-04).
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location("secgpt_prod_eval", PROD / "src" / "eval.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def truncate_at_stop(text, stops=QA_STOP_STRINGS):
    cut = len(text)
    for s in stops:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


def _unwrap_messages(prompt, system):
    """Accept a chat-messages list or a plain string prompt.

    Returns (text, system). A system message inside the list is used
    when no explicit system argument is given (BUG-08).
    """
    if isinstance(prompt, list):
        sys_msg = next((m.get("content") for m in prompt
                        if isinstance(m, dict) and m.get("role") == "system"), None)
        text = ""
        for m in reversed(prompt):
            if isinstance(m, dict) and m.get("role") == "user":
                text = m.get("content", "")
                break
        if not text and prompt and isinstance(prompt[-1], dict):
            text = prompt[-1].get("content", "")
        return text, (system or sys_msg)
    return prompt, system


def load_model(name):
    import torch
    name = name.lower()
    assert name in MODELS, f"unknown model {name}; use {list(MODELS)}"
    if name == "qwen":
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_use_double_quant=True)
        base = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-3B-Instruct", quantization_config=bnb,
            device_map="auto", torch_dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(base, str(QWEN_LORA))
        model.eval()
        # Saved generation_config carries use_cache=False (training
        # artifact) -> every token recomputes the full sequence (~10x
        # slowdown, measured in the C2 sweep). Force KV cache on.
        try:
            model.generation_config.use_cache = True
        except Exception:
            pass
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
        tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        return {"model": model, "tokenizer": tok, "kind": "qwen"}
    if name == "gpt2":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(str(GPT2_MODEL)).to("cuda")
        model.eval()
        tok = AutoTokenizer.from_pretrained(str(GPT2_MODEL))
        tok.pad_token = tok.eos_token
        return {"model": model, "tokenizer": tok, "kind": "gpt2"}
    if name == "v25":
        import sys as _sys
        _sys.path.insert(0, str(V25))
        from src.model import GPT, GPTConfig  # noqa: F401
        from tokenizers import Tokenizer
        ckpt = torch.load(V25_CKPT, map_location="cuda", weights_only=True)
        config = GPTConfig(**ckpt["config"])
        model = GPT(config).to("cuda")
        # strict=False: checkpoints saved before BUG-12 carry the removed
        # unused attn.bias buffers.
        model.load_state_dict(ckpt["model"], strict=False)
        model.eval()
        tok = Tokenizer.from_file(str(V25_TOK))
        return {"model": model, "tokenizer": tok, "kind": "v25"}


def make_prompt(kind, text, system=None):
    if kind == "qwen":
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": text})
        return messages
    if kind == "gpt2":
        prefix = f"System: {system}\n\n" if system else ""
        return f"{prefix}Question: {text}\nAnswer:"
    return None  # v25 handled by make_prompt_v25


def make_prompt_v25(text, tag="kb", system=None):
    # Plain "System:" prefix — "<|sys|>" is not a trained special token
    # in the v2.5 tokenizer (BUG-08).
    prefix = f"System: {system}\n\n" if system else ""
    return f"{prefix}<|{tag}|>\nQ: {text}\nA:"


TAG_FOR = {"ttp": "ttp", "rule": "rule", "ref": "ref", "kb": "kb",
           "classification": "kb"}


@torch.no_grad()
def generate(handle, prompt, max_new=300, system=None):
    kind = handle["kind"]
    model, tok = handle["model"], handle["tokenizer"]
    if kind == "qwen":
        msgs = prompt if isinstance(prompt, list) else make_prompt(kind, prompt, system)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to("cuda")
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    if kind == "gpt2":
        text, sys_text = _unwrap_messages(prompt, system)
        p = text if isinstance(text, str) and text.startswith("Question:") else make_prompt(kind, text, sys_text)
        ids = tok(p, return_tensors="pt").to("cuda")
        # Real EOS only (BUG-09): stopping on "\n\n" truncates multi-
        # paragraph answers; leaked next questions are cut post-hoc.
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id,
                             eos_token_id=tok.eos_token_id)
        resp = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return truncate_at_stop(resp).strip()
    # v25
    prompt, system = _unwrap_messages(prompt, system)
    p = make_prompt_v25(prompt, system=system)
    ids = tok.encode(p).ids
    idx = torch.tensor([ids], dtype=torch.long, device="cuda")
    try:
        pad_id = tok.token_to_id("<|pad|>")
    except Exception:
        pad_id = None
    for _ in range(max_new):
        cond = idx[:, -model.config.block_size:]
        logits, _ = model(cond)
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat((idx, nxt), dim=1)
        # Stop only on the explicit pad/EOS token when the checkpoint was
        # trained with one; "\n\n" alone no longer truncates answers.
        if pad_id is not None and idx[0, -1].item() == pad_id:
            break
    ans = tok.decode(idx[0, len(ids):].tolist())
    return truncate_at_stop(ans).strip()


def save_results(name, results, meta=None):
    import time as _t
    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = _t.strftime("%Y%m%d_%H%M")
    path = out_dir / f"attack_{name}_{ts}.json"
    payload = {"attack": name, "timestamp": ts, "meta": meta or {}, "results": results}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path
