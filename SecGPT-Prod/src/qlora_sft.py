"""
qlora_sft.py — SecGPT-Prod: QLoRA SFT on Qwen2.5-3B-Instruct with 31K security Q&A pairs.

4-bit quantized base + LoRA adapters. Fits in ~5 GB VRAM.

Prompt format (BUG-01): training now renders Qwen2.5's native ChatML via
tokenizer.apply_chat_template — the exact format eval/inference use — as a
prompt/completion dataset with completion-only loss. The pre-fix training
format ("<|user|>...<|end|><|assistant|>...", non-special strings for
Qwen2.5) remains available via --prompt-format legacy to reproduce the
historical v1/v/guides checkpoints.

Usage:
  python src/qlora_sft.py
  python src/qlora_sft.py --steps 2000 --lr 2e-4
  python src/qlora_sft.py --prompt-format legacy   # reproduce old checkpoints
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "sft_32k.jsonl"
OUTPUT_DIR = ROOT / "stage1_sft" / "output" / "qwen_qlora"

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
MAX_SEQ_LEN = 512


def format_example(example):
    """Legacy (pre-BUG-01) Phi-3-style text format. Kept only so the
    historical checkpoints can be reproduced with --prompt-format legacy."""
    text = f"<|user|>\n{example['instruction']}<|end|>\n<|assistant|>\n{example['response']}<|end|>"
    return {"text": text}


def make_chat_formatter(tokenizer):
    """Prompt/completion formatter using Qwen2.5's native ChatML template.

    The prompt is exactly what eval/inference render (apply_chat_template
    with add_generation_prompt=True, including Qwen's default system
    prompt); the completion is the response terminated by the model's
    real EOS token (<|im_end|> for Qwen2.5-Instruct).
    """
    eos = tokenizer.eos_token or "<|im_end|>"

    def format_chat(example):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": example["instruction"]}],
            tokenize=False, add_generation_prompt=True)
        return {"prompt": prompt, "completion": example["response"] + eos}

    return format_chat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--prompt-format", choices=["chat", "legacy"], default="chat",
                        help="chat (default): native Qwen2.5 ChatML, completion-only loss; "
                             "legacy: pre-fix <|user|>/<|assistant|> text format")
    parser.add_argument("--resume", action="store_true", help="resume from latest checkpoint in output dir")
    args = parser.parse_args()
    data_path = Path(args.data)
    output_dir = Path(args.output_dir)

    print("=" * 60)
    print("SecGPT-Prod — Qwen2.5-3B QLoRA SFT")
    print("=" * 60)

    # Load the tokenizer up front: the chat formatter needs its template.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"\n  Loading dataset: {data_path}")
    pairs = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))
    dataset = Dataset.from_list(pairs)
    if args.prompt_format == "chat":
        dataset = dataset.map(make_chat_formatter(tokenizer))
        dataset = dataset.remove_columns(
            [c for c in dataset.column_names if c not in ("prompt", "completion")])
    else:
        dataset = dataset.map(format_example)
        dataset = dataset.remove_columns(
            [c for c in dataset.column_names if c != "text"])
    print(f"  Dataset: {len(dataset):,} examples (prompt-format={args.prompt_format})")

    print(f"\n  Loading {MODEL_NAME} (4-bit quantized)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    params = sum(p.numel() for p in model.parameters())
    trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model loaded: {params:,} total params")

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  LoRA adapters: {trainable:,} trainable params ({trainable/params*100:.2f}% of total)")

    output_dir.mkdir(parents=True, exist_ok=True)

    sft_kwargs = {}
    if args.prompt_format == "chat":
        # Prompt/completion dataset: mask prompt tokens, train on completion.
        sft_kwargs = {"completion_only_loss": True}
    else:
        sft_kwargs = {"dataset_text_field": "text", "completion_only_loss": False}
    training_args = SFTConfig(
        output_dir=str(output_dir),
        max_steps=args.steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        logging_steps=100,
        save_steps=100,
        save_total_limit=2,
        bf16=True,
        optim="paged_adamw_8bit",
        max_length=MAX_SEQ_LEN,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        **sft_kwargs,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print(f"\n  Training config:")
    print(f"    Steps: {args.steps}")
    print(f"    Effective batch: {args.batch_size} × {args.grad_accum} = {args.batch_size * args.grad_accum}")
    print(f"    LR: {args.lr} (cosine, 100 warmup)")
    print(f"    LoRA: r={args.lora_r}, alpha={args.lora_alpha}")
    print(f"    Max seq len: {MAX_SEQ_LEN}")
    print(f"    Optimizer: paged_adamw_8bit")
    print(f"\n  Starting training...")

    resume_from = None
    if args.resume:
        checkpoints = sorted(output_dir.glob("checkpoint-*"),
                             key=lambda p: int(p.name.split("-")[1]))
        if checkpoints:
            resume_from = str(checkpoints[-1])
            print(f"  Resuming from {resume_from}")
        else:
            print("  --resume set but no checkpoint found; starting fresh")

    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume_from)
    total = time.time() - t0

    print(f"\n  Training complete in {total:.0f}s ({total/60:.1f} min)")

    model.save_pretrained(output_dir / "final")
    tokenizer.save_pretrained(output_dir / "final")
    print(f"  Saved: {output_dir / 'final'}")

    log = {
        "model": MODEL_NAME,
        "params_total": params,
        "params_trainable": trainable,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "steps": args.steps,
        "lr": args.lr,
        "batch_effective": args.batch_size * args.grad_accum,
        "dataset_size": len(dataset),
        "prompt_format": args.prompt_format,
        "total_time_s": round(total, 1),
        "max_seq_len": MAX_SEQ_LEN,
    }
    with open(output_dir / "train_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"  DONE — Qwen2.5-3B + LoRA trained on {len(dataset):,} security Q&A pairs")
    print(f"  Test: python src/quality_check.py")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
