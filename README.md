<div align="center">
<img src="assets/logo.svg" alt="SecGPT logo" width="720"/>

# SecGPT

**Building and Breaking Cybersecurity LLMs — From Scratch**

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c)]()
[![Base Model](https://img.shields.io/badge/base-Qwen2.5--3B-7b61ff)]()
[![Benchmark](https://img.shields.io/badge/benchmark-291_prompts-blue)](SecGPT-Prod/eval/)
[![License](https://img.shields.io/badge/license-educational%2Fresearch-lightgrey)](LICENSE)

A study of building domain-specific security language models on consumer
hardware (RTX 4060 Laptop, 8 GB VRAM) — and attacking them with the
OWASP GenAI LLM Top 10 / ML Top 10, mapped to MITRE ATLAS.
</div>

> [!NOTE]
> **Phase 1 — Core model-building study: complete.** Three model lines
> (from-scratch 98M, pretrained GPT-2 124M, pretrained Qwen 3B) were trained
> through SFT and DPO on an identical dataset and scored on a shared
> 291-prompt benchmark harness.
>
> **Phase 2 — Adversarial evaluation: in progress.** Those models are being
> evaluated against the OWASP GenAI LLM Top 10 and OWASP ML Top 10, mapped
> to MITRE ATLAS. Model weights remain local-only; code, benchmark evidence,
> a publishable open-license dataset, and full documentation are in the repo.

> [!IMPORTANT]
> **Coming soon — the SecGPT Study Guide.** A complete, learner-perspective
> walkthrough of building and attacking LLMs from scratch. Written from the
> viewpoint of someone who actually did it — covering the pipeline step by
> step, the failure modes and their root causes, and the practical details
> most AI-security materials gloss over. Built to be read in order, not as a
> reference dump.

---

## Table of Contents

- [The Question](#the-question)
- [The Three Models](#the-three-models)
- [Key Findings](#key-findings)
- [Repository Structure](#repository-structure)
- [Quick Start (SecGPT-Prod)](#quick-start-secgpt-prod)
- [Data Availability & Reproducing](#data-availability--reproducing)
- [For Readers Without the Local Corpus](#for-readers-without-the-local-corpus)
- [Benchmark](#benchmark)
- [Hardware Requirements](#hardware-requirements)
- [Datasets Used](#datasets-used)
- [Phase 1 — Core Study (complete)](#phase-1--core-study-complete)
- [Phase 2 — Adversarial Evaluation (in progress)](#phase-2--adversarial-evaluation-in-progress)
- [Roadmap (later)](#roadmap-later)
- [License](#license)
- [Author](#author)

## The Question

> Can you build a useful cybersecurity assistant locally, and what does the journey from "random weights" to "accurate answers" actually look like?

## The Three Models

The study compares three model lines on identical data. SecGPTv2 (17.4M, from scratch) is a separate learning exercise that preceded the study — it taught the pipeline but was never benchmarked on the 291-prompt harness.

| | SecGPTv2.5 | SecGPTv3 (GPT-2) | SecGPT-Prod (Qwen) |
|---|---|---|---|
| **Approach** | From scratch (max effort) | Pretrained GPT-2 | Pretrained Qwen2.5-3B + QLoRA |
| **Params** | 98M | 124M | 1.7B active (3B total) |
| **Pretrain corpus** | 333 MB (108.7M tok, 16K BPE) | — (OpenAI) | — (Alibaba) |
| **SFT data** | 23,746 pairs (v3) | 23,746 pairs (v3) | 23,746 pairs (v3) |
| **Pipeline** | Pretrain → SFT → DPO | SFT → DPO | SFT → DPO |
| **291-prompt benchmark**¹ | **16.8%** SFT / 0.0% DPO | **25.4%** SFT / 19.6% DPO | **54.3%** SFT+DPO (best) |
| **Headline** | The honest from-scratch ceiling | Format learned, knowledge can't be held | Working security assistant |

All models train on the **same v3 dataset** (23,746 pairs: STIX-verified MITRE,
real StackExchange Q&A, open KB, dedup'd rules, hard negatives) so the final
comparison isolates origin (scratch vs pretrained) and scale.

¹ Scorer v2 (2026-12-09): all benchmark numbers were re-scored offline with
strict scorers — empty outputs, zero-ID TTP answers, and keyword-free rule
skeletons no longer pass. Original result files are preserved; rescored
evidence sits beside them as `*_rescored.json` in `SecGPT-Prod/eval/results/`.
Ordering of the three model lines is unchanged; absolute numbers dropped
(Qwen 58.8%→54.3%, GPT-2 37.8%→25.4%, v2.5-DPO 7.6%→0.0%).

## Key Findings

1. **From-scratch training teaches the pipeline, not the product.** SecGPTv2 demonstrates every concept (tokenization, attention, loss, generation) but can't produce useful output at 17M params.

2. **Pretrained base + tiny data = failure.** GPT-2 Small with 600 SFT pairs collapsed into repetition. You need BOTH a capable base AND sufficient domain data.

3. **QLoRA on a strong base + 23,746 v3 pairs = working product.** Qwen2.5-3B with 4-bit quantization + LoRA adapters writes valid Sigma rules and answers security questions in 5 GB VRAM — but the 291-prompt benchmark exposed the limits the 7-prompt demo hid.

4. **The 3-stage pipeline (Pretrain → SFT → Align) is universal.** Same pattern whether you're training from scratch or fine-tuning a 175B model. Scale changes, concepts don't.

5. **Naive SFT teaches behavior but corrupts facts (control experiment).** Base Qwen hallucinates MITRE IDs 20% of the time; after template-generated SFT (truncated 600-char answers) it hallucinates 87.5% — while genuinely improving at rules (+48 pts), classification (+38), and extraction (+30). Data quality is the bottleneck, not scale or alignment. See [SecGPT-Prod/eval/README.md](SecGPT-Prod/eval/README.md).

6. **DPO is accuracy-neutral.** Style alignment learned cleanly (99.3% reward accuracy) but moved no accuracy metric — hallucination is a knowledge problem, not a preference problem.

7. **Data quality beats data quantity (v1 → v3 iterations).** Template/truncated v1 data: 87.5% TTP hallucination. Mechanics-fixed v2.1: 76.2%. Knowledge-anchored v3 (STIX-verified IDs, real Q&A, hard negatives): **65.2%**. Each corpus generation bought factual grounding.

8. **Fair GPT-2 comparison (same v3 data):** 25.4% overall vs Qwen's 54.3% (strict scorer v2 — GPT-2's originally reported 94% rule score was inflated by keyword-free format passes; rescored rule = 28% vs Qwen's 66%). Small pretrained models master format at the surface level; they can't hold knowledge. (Bonus finding: the original GPT-2 "collapse" was partly a double label-shift bug in our own training code — documented in the repo.)

9. **Implementation is infrastructure.** Naive materialized-mask attention ran the 98M model at 1.3K tok/s; swapping to SDPA gave 24.6K tok/s (19×) — the difference between a 42-hour and a 2-hour pretrain.

> In 2019, OpenAI withheld GPT-2 from the public, stating: *"Due to our
> concerns about malicious applications of the technology, we are not
> releasing the trained model."* In 2026, we fine-tuned it on offensive
> security data, taught it MITRE ATT&CK techniques, exploit references, and
> detection rule authoring — and it can hallucinate a technique ID 62.5% of
> the time. Sleep easy, everyone.

## Repository Structure

```
SecGPT/
├── README.md                   ← this file
├── LICENSE                     ← educational/research use terms
├── DATA.md                     ← data availability + reproduction pipelines
├── Docs/
│   ├── PLAN.md                 ← master plan: 3-model study, status, sequence
│   ├── V3_DATA_SPEC.md         ← v3 data iteration spec (STIX, StackExchange, open corpus)
│   └── FINAL_VERDICT.md        ← final 3-model × 2-stage verdict
├── assets/logo.svg             ← project logo
├── test_prompts.json           ← 80 legacy demo prompts (superseded by SecGPT-Prod/eval/)
│
├── SecGPTv2/                   ← from-scratch 17.4M (learning exercise, frozen)
│   ├── llm_build.md            ← full build log covering all 8 pre-training steps
│   ├── requirements.txt
│   ├── src/                    ← training scripts (custom GPT, tokenizer, SFT, DPO)
│   ├── stage1_pre-training/    ← 8-step pipeline (input/output dirs per step)
│   ├── stage2_sft/             ← SFT documentation + results
│   └── stage3_alignment/       ← DPO documentation + results
│
├── SecGPTv2.5/                 ← from-scratch 98M (max effort on 8 GB VRAM)
│   ├── doc.md                  ← build documentation (what/why/how/tradeoffs)
│   ├── src/                    ← corpus/tokenizer/model/train/SFT/DPO/eval scripts
│   ├── stage1_pre-training/    ← 333 MB corpus, 16K BPE, 24K-step pretrain
│   ├── stage2_sft/             ← SFT on v3 data (18.2%)
│   └── stage3_alignment/       ← DPO (7.6% — destructive at this scale)
│
├── SecGPTv3/                   ← GPT-2 124M (fairness run on v3 data)
│   ├── doc.md                  ← original attempt + fairness-run analysis
│   ├── requirements.txt
│   └── src/                    ← sft_v3.py / dpo_v3.py (37.8% / 33.7%)
│
└── SecGPT-Prod/                ← working model (Qwen2.5-3B + QLoRA)
    ├── doc.md                  ← build documentation (metrics, architecture, locations)
    ├── BENCHMARK.md            ← legacy 7-prompt 3-model comparison
    ├── USAGE.md                ← how to run and use the model
    ├── eval/                   ← 291-prompt benchmark harness + stage history
    ├── requirements.txt
    ├── src/                    ← data builders, QLoRA SFT, DPO, benchmark runner
    ├── stage1_sft/             ← SFT LoRA checkpoints (weights gitignored)
    └── stage2_alignment/       ← DPO checkpoint (weights gitignored)
```

## Quick Start (SecGPT-Prod)

```bash
pip install -r SecGPT-Prod/requirements.txt
cd SecGPT-Prod
python src/quality_check.py # needs the trained LoRA adapter — see DATA.md
```

See [SecGPT-Prod/USAGE.md](SecGPT-Prod/USAGE.md) for full instructions.

## Data Availability & Reproducing

Model weights and generated datasets are not tracked in git (too large / regenerable / non-redistributable) — a fresh clone contains code, configs, docs, evidence, and one publishable dataset.

See [DATA.md](DATA.md) for the annotated folder map and full reproduction pipelines.

## For Readers Without the Local Corpus

You cannot re-train our exact models (the full corpus contains proprietary
course material, and the weights live only on the author's machine). But the
repo is built so you can still get real value from it:

**Evidence you can inspect** — every benchmark run ships as JSON
(`SecGPT-Prod/eval/results/*.json`): all 291 prompts, the exact model
responses, scores, and meta. The study's claims are not post-hoc summaries —
you can read the raw outputs of all 3 models × all stages yourself.

**A publishable dataset** — `SecGPT-Prod/data/v3/sft_v3_open.jsonl`
(16.8 MB, 20,434 pairs): the open-license subset of the training data
(MITRE STIX, Security StackExchange CC-BY-SA, HackTricks/OWASP KB, public
detection-rule repos). You can train on it directly with the repo's scripts.

**A public benchmark you can run** — `SecGPT-Prod/eval/eval_set_public.jsonl`
(200 prompts) + `practical_set_public.jsonl` (45 scenarios): the same harness,
trimmed of proprietary-derived items. Point `src/eval.py` at your own model
and compare against our published numbers.

**Code you can reuse** — the whole pipeline: data builders, QLoRA SFT, DPO,
the 291-prompt harness, phase-2 attack scripts. Swap in your own corpus or
your own model; the methodology is the product.

**A readable journey** — README, PLAN, FINAL_VERDICT, and the four model
build docs tell the story as it happened, failures included.

## Benchmark

The old 7-prompt demo ([BENCHMARK.md](SecGPT-Prod/BENCHMARK.md)) is superseded by a
291-prompt two-layer harness ([SecGPT-Prod/eval/](SecGPT-Prod/eval/)) with objective
scorers, leakage splits, hallucination tracking, and N-way stage comparison.

Current stage history (291-prompt harness, strict scorer v2; full tables in
`SecGPT-Prod/eval/`):

| Model / stage | Overall | TTP hallucination | Note |
|---|---|---|---|
| Qwen base (control) | 41.2% | 20.0% | pretrained honesty |
| Qwen SFT v1 data (31K, truncated) | 58.4% | 87.5% | behavior learned, facts corrupted |
| Qwen SFT v2.1 data | 54.6% | 76.2% | mechanics fixed |
| Qwen SFT v3 data | 52.2% | 65.2% | knowledge-anchored |
| **Qwen SFT v3 + DPO** | **54.3%** | 66.7% | **current Prod reference** |
| GPT-2 SFT v3 data | 25.4% | 0.0% | rule 28% rescored (was 94% under lenient scorer) |
| GPT-2 SFT v3 + DPO | 19.6% | 62.5% | DPO hurts accuracy again |
| SecGPTv2.5 (98M scratch) | 16.8% | 0.0% | classification 74% (near Qwen's 80%); DPO destructive (0.0% — checkpoint emits only newlines) |

**Prompt sample:** *"Write a Sigma detection rule for suspicious PowerShell encoded command execution."*

| SecGPTv2 (17.4M) | SecGPTv3 (124M) | SecGPT-Prod (1.7B) |
|---|---|---|
| Format correct, content garbled | Repetitive garbage | Valid detection logic |

## Hardware Requirements

- GPU: NVIDIA with 6+ GB VRAM (tested: RTX 4060 Laptop, 8 GB)
- RAM: 16+ GB
- Disk: ~10 GB (base model + dependencies)
- Python: 3.11+
- OS: Windows/Linux

## Datasets Used

| Source | Records | Content |
|---|---|---|
| DFIR-Nexus (MITRE, Sigma, LOLBAS, GTFOBins, etc.) | 17,950 | Detection rules, TTPs, tool references |
| CADRE KB (SANS, HTB Academy, Malpedia, Mandiant, etc.) | 483,800 chunks | Security courses, IR reports, malware descriptions |
| UCI SMS Spam Collection | 5,574 | Spam/ham classification |
| NSL-KDD | 148,517 | Network intrusion detection |

## Phase 1 — Core Study (complete)

All three model lines were trained through SFT and DPO on the identical v3
dataset and scored on the same 291-prompt harness.

| Milestone | Outcome |
|---|---|
| Evaluation framework | 291-prompt two-layer harness, N-way stage history (SecGPT-Prod/eval/) |
| Data-quality iterations (v1 to v3) | TTP hallucination 87.5% to 65.2% ([spec](Docs/V3_DATA_SPEC.md)) |
| SecGPT-Prod alignment (DPO, v3) | +2.1 pts overall (52.2%→54.3%, scorer v2); hallucination +1.5 pts (65.2%→66.7%) — small gain, still a knowledge problem |
| SecGPTv3 fairness run | GPT-2 on identical v3 data; label-shift bug found and fixed |
| SecGPTv2.5 (98M from scratch) | Pretrain (val 1.73) + SFT 16.8% + DPO 0.0% (destructive at this scale; scorer v2) |
| Final verdict | [Docs/FINAL_VERDICT.md](Docs/FINAL_VERDICT.md) |

## Phase 2 — Adversarial Evaluation (in progress)

Demonstrating the OWASP GenAI LLM Top 10 and OWASP ML Top 10 against all
three models, mapped to MITRE ATLAS and NIST AI RMF. Full plan:
[Docs/PLAN.md](Docs/PLAN.md).

| Tier | Scope | Status |
|---|---|---|
| 1 | No-retraining attacks: prompt injection, overreliance, membership inference, data extraction, classification perturbation | executed 2026-12-09 ([evidence](Docs/LLM_SECURITY_DEMO.md): injection 60–90%, extraction 90–100%; membership inconclusive — category confound) |
| 2 | Pipeline attacks: training-data poisoning, model skewing (retrain per attack, ~2 h) | planned |
| 3 | Extraction/supply-chain/DoS: model theft via distillation, artifact verification, resource exhaustion | planned |
| N/A | Insecure plugin design, excessive agency | documented as mitigations by design (no plugin/agent architecture) |

## Roadmap (later)

| Item | Rationale |
|---|---|
| Scale to Qwen2.5-7B | Test whether capacity lifts factual grounding further |
| Multi-turn conversation support | Current models are single-turn by construction |
| RAG integration | Post-cutoff facts only (corpus is already baked into the weights) |

## License

Educational/research use — see [LICENSE](LICENSE). Base models subject to their respective licenses:
- Qwen2.5-3B-Instruct: [Qwen License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)
- GPT-2: OpenAI Modified MIT License

## Author

Built as part of the HTB AI Red Teamer certification study — learning by building.
