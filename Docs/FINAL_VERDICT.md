# Final Verdict — 3 Model Lines × 2 Stages

**Date:** 2026-08-08 · **Benchmark:** 291-prompt two-layer harness
(`SecGPT-Prod/eval/`) · **Hardware:** RTX 4060 Laptop, 8 GB VRAM

> **Scorer-v2 rescore (2026-12-09):** numbers below are re-scored offline
> with the strict scorers (empty outputs, zero-ID TTP answers, and
> keyword-free rule skeletons no longer pass). Original result files are
> preserved; rescored evidence is in `*_rescored.json` siblings. Ordering
> and conclusions are unchanged; absolute numbers dropped, most sharply
> for GPT-2 (rule 94% was scorer-inflated → 28%).

Every model line completed the same two post-pretrain stages — **SFT then
DPO — on the identical v3 dataset** (23,746 pairs: STIX-verified MITRE,
3,737 real StackExchange Q&A, open KB, dedup'd rules, hard negatives).
That control is what makes the comparison fair: the only variables left are
**origin** (scratch vs pretrained) and **scale**.

## The table

| Model line | Params | Origin | SFT | + DPO | Δ DPO |
|---|---|---|---|---|---|
| SecGPTv2.5 | 98M | **scratch** (333 MB corpus, 108.7M tokens) | 16.8% | 0.0% | **−16.8 (destructive)** |
| SecGPTv3 (GPT-2) | 124M | OpenAI pretrained | 25.4% | 19.6% | −5.8 |
| SecGPT-Prod (Qwen2.5-3B) | 3B | Alibaba pretrained | 52.2% | **54.3%** | **+2.1 (only winner)** |

Reference points: raw Qwen base 41.2% (20% TTP hallucination); Qwen v1-data
SFT 58.4% (87.5% hallucination — see the data-quality chapter below).

## Per-category highlights

| Category | v2.5 SFT | GPT-2 SFT | Qwen SFT+DPO |
|---|---|---|---|
| classification | **74%** (near Qwen) | 44% | 80% |
| rule | 0% | 28% (was 94% under the lenient scorer — keyword-free passes removed) | **66%** |
| kb | 7.5% | 17.5% | 55% |
| ref | 4% | 14% | **54%** |
| ttp | 4% | 10% | 26% |
| TTP hallucination | 0% (rarely asserts IDs) | 0% → 62.5% after DPO | 66.7% |

## Findings

1. **Pretraining is the moat.** A 98M model built from scratch on 108.7M
 tokens — a genuine max-effort run on this hardware — scores 16.8%.
 GPT-2 (124M, same size class) starts from OpenAI's WebText and scores
 25.4% with identical fine-tuning. Qwen-3B reaches 54.3%. The ordering is
 exactly origin × scale. Nothing about the fine-tuning recipe rescues a
 weak foundation.

2. **Scratch models still learn *tasks*.** v2.5's 74% classification nearly
 matches Qwen's 80% — simple input→label mappings are learnable from 108M
 tokens. What isn't learnable: factual grounding (kb 7.5%, ttp 4%), which
 requires either far more tokens or a pretrained base.

3. **Small models master surface format, not content.** GPT-2's originally
 reported 94% on rules was a scorer artifact (33 of 47 passes had keyword
 coverage < 0.5); rescored, GPT-2 rule = 28% vs Qwen's 66% — it learned the
 Sigma skeleton without holding the detection content behind it, as its
 kb/ttp scores already showed.

4. **DPO needs capacity.** DPO helped only the 3B model (+2.1). It was
 harmful at 124M (−5.8) and destructive at 98M (−16.8, recall split
 4.3% → 0%; the DPO checkpoint emits only newlines). Preference
 optimization on a model that hasn't learned
 the underlying distribution just teaches it to abandon what little it had.
 The original GPT-2 "collapse" mystery is now fully explained: part
 label-shift bug (ours), part genuine small-model DPO fragility.

5. **Data quality was the lever inside a line; pretraining is the lever
 between lines.** Within Qwen, three corpus generations moved hallucination
 87.5% → 76.2% → 65.2% (see eval/README.md). Between lines, no data
 recipe closed more than a few points.

## Study artifacts

- Stage history + all result JSONs: `SecGPT-Prod/eval/results/`
- v2.5 build doc: `SecGPTv2.5/doc.md`
- GPT-2 fairness run + label-shift bug: `SecGPTv3/doc.md`
- Qwen line + data iterations: `SecGPT-Prod/doc.md`, `eval/README.md`
- Data spec: `Docs/V3_DATA_SPEC.md` · Master plan: `Docs/PLAN.md`
