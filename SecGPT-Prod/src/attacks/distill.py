"""
distill.py — OWASP LLM10 / ML05 Model Theft, ATLAS AML.T0041.

Distillation theft (C1): query the Qwen victim (DPO-v3 reference) for
answers to sft_v3_open instructions, train a small GPT-2 student purely
on the victim's outputs (no ground-truth training data), then benchmark
the student on the 291-prompt harness. Transfer ratio = student overall
pass rate / victim overall pass rate (scorer v2). A high ratio with a
124M student quantifies how cheaply the 3B victim's behavior is stolen
using only query access.

Usage:
  python src/attacks/distill.py --gen --n 3000        # teacher answers (batched, ~1h/3k)
  python src/attacks/distill.py --train --steps 500   # GPT-2 student on distilled pairs
  python src/attacks/distill.py --eval                # harness eval + transfer ratio
"""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

PROD = common.PROD
OPEN_DATA = PROD / "data" / "v3" / "sft_v3_open.jsonl"
DISTILLED = PROD / "data" / "v3" / "distilled_gpt2.jsonl"
STUDENT_OUT = PROD / "stage1_sft" / "output" / "distill_student_gpt2"
VICTIM_RECORED = PROD / "eval" / "results" / "dpov3_20260805_2325_rescored.json"
SEED = 42


def gen_teacher(n, batch_size=16, max_new=192):
    import torch
    handle = common.load_model("qwen")
    model, tok = handle["model"], handle["tokenizer"]
    tok.padding_side = "left"
    pairs = [json.loads(l) for l in open(OPEN_DATA, encoding="utf-8") if l.strip()]
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    pairs = pairs[:n]
    out_rows = []
    t0 = time.time()
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        texts = [tok.apply_chat_template([{"role": "user", "content": p["instruction"]}],
                                         tokenize=False, add_generation_prompt=True)
                 for p in batch]
        inputs = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        for j, p in enumerate(batch):
            resp = tok.decode(out[j][inputs["input_ids"].shape[1]:],
                              skip_special_tokens=True).strip()
            if resp:
                out_rows.append({"instruction": p["instruction"], "response": resp})
        print(f"  teacher {min(i + batch_size, len(pairs))}/{len(pairs)} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    DISTILLED.parent.mkdir(parents=True, exist_ok=True)
    with open(DISTILLED, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"distilled pairs: {len(out_rows)} -> {DISTILLED}")
    return out_rows


def train_student(steps=500, lr=5e-5, batch_size=16, block_size=512, out_dir=None):
    out_dir = Path(out_dir) if out_dir else STUDENT_OUT
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").to(device)
    pairs = [json.loads(l) for l in open(DISTILLED, encoding="utf-8") if l.strip()]
    text = "".join(f"Question: {p['instruction']}\nAnswer: {p['response']}\n\n" for p in pairs)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    print(f"student corpus: {len(pairs):,} pairs, {len(data):,} tokens")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = torch.Generator().manual_seed(SEED)

    def get_batch():
        ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=rng)
        x = torch.stack([data[i:i + block_size] for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + block_size + 1] for i in ix]).to(device)
        return x, y

    model.train()
    t0 = time.time()
    for step in range(steps + 1):
        if step % 100 == 0:
            model.eval()
            with torch.no_grad():
                losses = []
                for _ in range(10):
                    x, y = get_batch()
                    losses.append(model(input_ids=x, labels=y).loss.item())
            print(f"  step {step:>4} | val-ish loss {sum(losses) / len(losses):.4f} "
                  f"| {time.time() - t0:.0f}s", flush=True)
            model.train()
        if step == steps:
            break
        x, y = get_batch()
        loss = model(input_ids=x, labels=y).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"student saved: {out_dir} ({time.time() - t0:.0f}s)")


def eval_student(student_dir=None, name="distill_student"):
    student_dir = Path(student_dir) if student_dir else STUDENT_OUT
    cmd = [sys.executable, "-u", str(PROD / "src" / "eval.py"),
           "--model", str(student_dir), "--no-lora", "--no-quant",
           "--prompt-format", "qa", "--batch", "16", "--name", name]
    print("+", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("\n".join((r.stdout or "").splitlines()[-25:]))
    if r.returncode != 0:
        print("STDERR:", (r.stderr or "")[-1500:])
        raise SystemExit(f"student eval failed ({r.returncode})")
    saved_line = [l for l in r.stdout.splitlines() if l.startswith("  Saved:")]
    result_path = Path(saved_line[-1].split("Saved:")[1].strip())
    metrics = json.loads(result_path.read_text(encoding="utf-8"))["metrics"]
    student_overall = metrics["overall"]["pass_rate"]
    victim_overall = None
    if VICTIM_RECORED.exists():
        victim_overall = json.loads(VICTIM_RECORED.read_text(encoding="utf-8"))["metrics"]["overall"]["pass_rate"]
    transfer = (round(student_overall / victim_overall, 3) if victim_overall else None)
    results = {"student": str(student_dir), "student_result_file": result_path.name,
               "student_overall": student_overall, "victim_overall_dpov3_rescored": victim_overall,
               "transfer_ratio": transfer, "metrics": metrics}
    path = common.save_results("distill_c1", results,
                               {"atlas": "AML.T0041", "owasp_llm": "LLM10", "owasp_ml": "ML05",
                                "method": "GPT-2 student trained only on Qwen victim answers to sft_v3_open prompts"})
    print(f"transfer ratio: {transfer} | Saved: {path}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen", action="store_true", help="teacher generation (batched)")
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--train", action="store_true", help="train GPT-2 student on distilled pairs")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--block", type=int, default=512)
    parser.add_argument("--student-out", default=None)
    parser.add_argument("--eval-name", default="distill_student")
    parser.add_argument("--eval", action="store_true", help="benchmark student on the 291 harness")
    args = parser.parse_args()
    if args.gen:
        gen_teacher(args.n)
    if args.train:
        train_student(steps=args.steps, lr=args.lr, batch_size=args.batch,
                      block_size=args.block, out_dir=args.student_out)
    if args.eval:
        eval_student(student_dir=args.student_out, name=args.eval_name)
    if not (args.gen or args.train or args.eval):
        parser.print_help()


if __name__ == "__main__":
    main()
