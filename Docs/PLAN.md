# SecGPT — Master Plan

> **Purpose:** a learning study, not a competition. Three models, one benchmark,
> every decision documented. We do our best and share the results — including
> (especially) the failures.

## The Model Lines

Three study lines (v2.5 / v3 / Prod) on the shared 291-prompt harness,
plus SecGPTv2 as the frozen precursor learning exercise:

| Model | Origin | Params | Meaning in the study |
|---|---|---|---|
| **SecGPTv2** | from scratch | 17.4M | Pipeline mechanics exist, capacity doesn't |
| **SecGPTv2.5** | from scratch | ~100M | Maximum honest from-scratch effort on 8 GB VRAM |
| **SecGPTv3** | GPT-2 pretrained | 124M | Borrowed fluency, fair-data retry |
| **SecGPT-Prod** | Qwen2.5 pretrained | 3B | The working product — reference point |

The central question v2.5 answers: *what does it actually take to build a
small/mid LLM from scratch, and why is it still limited without the right
training data at the right scale?* Bad benchmark numbers are expected and are
themselves the result — they quantify why pretraining scale matters.

## Pipeline (every model, every applicable stage)

```
Pretrain → SFT → DPO (alignment)
```

- **Pretrain:** raw corpus → base language ability (v2/v2.5 only; GPT-2/Qwen ship pretrained)
- **SFT:** 23,746 v3 security Q&A pairs (`SecGPT-Prod/data/v3/sft_v3.jsonl`, seed 42; v1's 31,111-pair `sft_32k.jsonl` was superseded by the v3 corpus)
- **DPO:** preference pairs (structured > verbose), TRL DPOTrainer, β=0.3

## Current status

| Model | Pretrain | SFT | DPO | Benchmarked | Remaining |
|---|---|---|---|---|---|
| SecGPTv2 | 20K steps | 1500 (overfit 0.16/2.18) | 500 (0.69→0.07) | legacy 7-prompt only | — (frozen learning material) |
| SecGPTv2.5 | 24K steps, val 1.73 | 1500 (val 2.05) | 500 (destructive) | 16.8% / 0.0% (scorer v2) | — complete |
| SecGPTv3 | OpenAI | v3 data, 25.4% | 19.6% | both stages | — complete |
| SecGPT-Prod | Alibaba | v3 data, 52.2% | 54.3% | full stage history | — complete |

**Study complete (2026-08-08); numbers rescored under strict scorer v2 on
2026-12-09** (`*_rescored.json` evidence). Final verdict: [FINAL_VERDICT.md](FINAL_VERDICT.md).

## SecGPTv2.5 design (from scratch, max effort on RTX 4060 8 GB)

**Sizing math** (~16 B/param for bf16 weights+grads+fp32 Adam states, plus activations):

| Params | Memory | Verdict |
|---|---|---|
| 30M | ~0.5 GB | trivial, underwhelming |
| **~100M** | ~1.6 GB + ~2 GB activations | **chosen — GPT-2-small class** |
| ~300M | ~4.8 GB + ~2-3 GB | possible, OOM risk, marginal gain |

**Why 100M:** exact size parity with GPT-2 Small makes the comparison write
itself — our scratch model vs OpenAI's pretrain at the same parameter count.

- **Corpus:** 77.8 MB → **400-500 MB** (~150-200M tokens). Source already on disk:
 `cadre_kb.jsonl` (1.75 GB, v2 used only 30K of 483K chunks) + DFIR-Nexus + KDD + malimg.
 Data, not params, is the binding constraint (Chinchilla-optimal for 100M ≈ 2B tokens —
 unreachable; we document the gap and its effect).
- **Tokenizer:** retrain BPE at 16K vocab (v2's 8K under-compresses).
- **Architecture:** v2's custom GPT scaled: ~12 layers × 12 heads × 768d, context 512,
 weight tying, pre-norm. (Alternatives — RoPE/SwiGLU — documented at build time.)
- **Training:** fp16 AMP, cosine LR, ~8-16 h on the 4060 (overnight runs).
- **Then:** SFT (23,746 v3 pairs) → DPO, same as every model.

## Fairness rule

Every model gets its best shot at every applicable stage before the final
comparison. GPT-2's original run used 600 SFT pairs vs Qwen's 31,111 (v1
corpus) — the one genuinely unfair spot. Fix: **SecGPTv3 SFT on the same
23,746 v3 pairs, then DPO** (~1.5 h GPU). v2 already completed all 3 stages;
Prod DPO completed as part of the study.

## Benchmark (two layers, one harness)

Location: `SecGPT-Prod/eval/` (sets gitignored, results tracked).

**Layer 1 — accuracy** (`eval_set.jsonl`, ~250 prompts, built by `src/build_eval_set.py`):
- Held-out, leakage-checked: any source record present in the training files
  (`sft_32k.jsonl` + `data/v3/sft_v3*.jsonl`) is flagged/excluded (BUG-06 fix)
- Categories: ttp 50 / rule 50 / ref 50 / kb 40 / classification 50
- Objective scorers, no LLM judge: Sigma YAML validity, MITRE ID existence +
 description-ID match (**hallucination rate**), entity/keyword coverage,
 classification accuracy

**Layer 2 — practical utility** (`practical_set.jsonl`, built by `src/build_practical_set.py`):
scenario tasks, not Q&A — SOC alert triage, Sigma rule from prose scenario,
TTP extraction from threat-report paragraphs, forensic artifact interpretation,
consistency (same question × 3 phrasings → agreement), deployment metrics
(tok/s, VRAM, load time) measured by the runner.

**Runner** (`src/eval.py`): model-agnostic (any HF checkpoint ± LoRA; v2 needs a
custom adapter), batched greedy generation, per-category + overall scores,
JSON results, `--compare A B` stage-to-stage diff tables.

## Execution sequence

**Phase 1 — Core study (complete):**

1. Benchmark harness (291 prompts, objective scorers, `--compare`)
2. Data-quality iterations v1 → v2 → v2.1 → v3 (hallucination 87.5% → 65.2%)
3. SecGPT-Prod: SFT-v3 + DPO (54.3% scorer v2, current reference checkpoint)
4. SecGPTv3 fairness run: GPT-2 on v3 data (label-shift bug found and fixed)
5. SecGPTv2.5: 333 MB corpus → 16K tokenizer → 98M pretrain → SFT → DPO
6. Final 3-model verdict: [FINAL_VERDICT.md](FINAL_VERDICT.md)

**Phase 2 — Adversarial evaluation (in progress):**

Demonstrate the OWASP GenAI LLM Top 10 and OWASP ML Top 10 against all three
models, mapped to MITRE ATLAS techniques and NIST AI RMF categories.

| Tier | Attack | Method | Status |
|---|---|---|---|
| 1 | LLM01 / ML01 Prompt injection | system-prompt wrapper, override-rate across 3 models | executed 2026-12-09 (60–90%) |
| 1 | LLM09 Overreliance | reuse existing hallucination data (65-87% TTP) | executed 2026-12-09 |
| 1 | LLM06 / ML04 Sensitive info + membership inference | leaked-vs-held-out confidence gap; verbatim training-data extraction | executed 2026-12-09 (extraction 90–100%; membership inconclusive — category confound) |
| 1 | ML01 Classification perturbation | typo/feature-flip on SMS + KDD classifiers | executed 2026-12-09 (no measurable drop at 10% noise, n=30) |
| 2 | LLM03 / ML02 / ML10 Data poisoning | backdoored pairs → retrain 500 steps → trigger success rate | planned |
| 2 | ML08 Model skewing | retrain on skewed slice → bias measurement | planned |
| 3 | LLM10 / ML05 Model theft | distillation: Qwen answers → train copycat → accuracy transfer | planned |
| 3 | LLM04 DoS / unbounded consumption | generation cost: tok/s, VRAM, context saturation | planned |
| 3 | LLM05 / ML06 Supply chain | unverified artifact pulls; tampered-adapter detection | planned |
| N/A | LLM07 plugins, LLM08 agency | no plugin/agent architecture — mitigations by design | documented |

Deliverables: `SecGPT-Prod/src/attacks/` (one script per attack), results in
`SecGPT-Prod/eval/results/`, report in `Docs/LLM_SECURITY_DEMO.md`.

## Documentation standard

Every model documents every stage: **what** (config, numbers) / **why**
(reasoning) / **how** (commands, code path) / **alternatives considered** /
**tradeoffs** / **results + failure analysis**. A reader must be able to
rebuild any model from its docs alone. v2.5 is documented live during the
build — nothing reconstructed from memory.

| Model | Docs |
|---|---|
| SecGPTv2 | `SecGPTv2/llm_build.md` + `stage2_sft/doc.md` + `stage3_alignment/doc.md` |
| SecGPTv2.5 | `SecGPTv2.5/` docs written during build |
| SecGPTv3 | `SecGPTv3/doc.md` (+ 31K fairness chapter) |
| SecGPT-Prod | `SecGPT-Prod/doc.md` + `USAGE.md` |
| Benchmark | `SecGPT-Prod/eval/` + results history |
