"""Builder/helper tests (BUG-07, BUG-11, BUG-12, BUG-01 formats). CPU-only."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from conftest import load_module  # noqa: E402


def test_chunk_text_min_chunk_filter():
    kb = load_module("b_kb_v3", SRC / "build_kb_v3.py")
    assert kb.chunk_text("t", "x" * 100) == []          # < MIN_CHUNK dropped
    assert kb.chunk_text("t", "x" * 500) == [("t", "x" * 500)]
    assert kb.chunk_text("t", "") == []
    # output path is data/v3/kb_v3.jsonl (BUG-07)
    assert kb.OUT.parent.name == "v3" and kb.OUT.name == "kb_v3.jsonl"


def test_short_fallbacks_never_bare_period():
    stix = load_module("b_stix", SRC / "build_stix_pairs.py")
    out = stix.short("x" * 500)
    assert out == "x" * 200
    v2 = load_module("b_sft_v2", SRC / "build_sft_v2.py")
    out2 = v2.short_desc("y" * 500)
    assert out2 == "y" * 250
    assert out2 != "."


def test_build_sft_v2_version_out_mapping():
    v2 = load_module("b_sft_v2b", SRC / "build_sft_v2.py")
    assert v2.VERSION_OUT == {"2": "sft_v2.jsonl", "2.1": "sft_v2_1.jsonl"}


def test_dpo_chat_prompt_is_qwen_chatml():
    dpo = load_module("b_dpo_data", SRC / "build_dpo_data.py")
    p = dpo.chat_prompt("What is T1059?")
    assert p.startswith("<|im_start|>system\n")
    assert "<|im_start|>user\nWhat is T1059?<|im_end|>\n<|im_start|>assistant\n" in p
    assert "<|user|>" not in p and "<|end|>" not in p


class _FakeTok:
    eos_token = "<|im_end|>"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return ("<|im_start|>system\nSYS<|im_end|>\n"
                f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n"
                "<|im_start|>assistant\n")


def test_qlora_chat_formatter_appends_eos():
    q = load_module("b_qlora", SRC / "qlora_sft.py")
    fmt = q.make_chat_formatter(_FakeTok())
    out = fmt({"instruction": "Q?", "response": "A."})
    assert out["prompt"].endswith("<|im_start|>assistant\n")
    assert out["completion"] == "A.<|im_end|>"
    legacy = q.format_example({"instruction": "Q?", "response": "A."})
    assert legacy["text"].startswith("<|user|>")


def test_normalize_text_collapses_case_and_ws():
    ev = load_module("b_eval_set", SRC / "build_eval_set.py")
    assert ev.normalize_text("  Foo\n\nBar  BAZ ") == "foo bar baz"


def test_gen_sigma_requires_seeded_rng_and_is_deterministic():
    b = load_module("b_sft32k", SRC / "build_sft_32k.py")
    import random
    # DFIR sources may be absent on a fresh clone: empty is acceptable,
    # but two same-seed calls must agree either way.
    a = b.gen_sigma(random.Random(42))
    c = b.gen_sigma(random.Random(42))
    assert [p["instruction"] for p in a] == [p["instruction"] for p in c]
