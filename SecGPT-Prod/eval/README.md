# SecGPT-Prod Benchmark

Two-layer benchmark harness. Replaces the old 7-prompt demo with objective,
leakage-aware, stage-comparable measurement.

## Layers

| Layer | File | Size | What it measures |
|---|---|---|---|
| Accuracy | `eval_set.jsonl` | 240 prompts | Knowledge recall + generalization per category |
| Practical | `practical_set.jsonl` | 51 scenarios | Real-world usefulness (triage, extraction, consistency) |

**Leakage policy:** DFIR-Nexus sources were fully consumed by training, so
their prompts measure trained-knowledge *recall*; kb/SMS/KDD have held-out
records and measure *generalization*. Every item is flagged `meta.leaked`;
results report both splits.

## Scorers (rule-based, no LLM judge)

| Category | Scorer |
|---|---|
| ttp | MITRE ID correctness + keyword coverage; tracks **hallucination rate** (invented/misattributed IDs) |
| rule | Canonical Sigma YAML schema **or** flat training format (`condition:`/`selection:`); keyword fallback |
| ref / forensic_interp | Entity mention + source keyword coverage |
| kb | Source keyword coverage |
| classification | Exact label match (spam/ham, normal/attack type) |
| soc_triage | Rubric: severity + verdict + recommended action (2 of 3 groups) |
| ttp_extract | ID recall vs source text, ≤1 extra invented |
| consistency | 3 phrasings → pairwise containment agreement ≥ 0.4 |

## Usage

```powershell
cd SecGPT-Prod

# rebuild the sets (requires ../SecGPTv2/data sources)
python src/build_eval_set.py
python src/build_practical_set.py

# run a checkpoint (batched greedy decoding, ~35 min on RTX 4060)
python src/eval.py --name sft500
python src/eval.py --lora stage2_alignment/output/.../checkpoint-XXX --name dpo
python src/eval.py --model openai-community/gpt2 --no-lora --name gpt2-sft

# fresh clone (no local corpus): use the git-tracked public sets
python src/eval.py --public --limit 2

# re-score saved results offline under current (strict) scorers
python src/eval.py --rescore results/sft500_20260803_2311.json   # writes *_rescored.json

# smoke test (2 prompts per category, ~2 min)
python src/eval.py --limit 2 --name smoke

# stage-to-stage comparison
python src/eval.py --compare results/sft500_xxx.json results/dpo_xxx.json
```

Results land in `eval/results/<name>_<timestamp>.json` (tracked in git as the
project's progress history). Eval sets are gitignored (`*.jsonl`).

## Stage history — SecGPT-Prod (Qwen2.5-3B)

Standard ritual: **every model is benchmarked after every training stage**
(base control, SFT, DPO, scale, multi-turn). Results in `eval/results/`;
N-way comparisons via `python src/eval.py --compare a.json b.json c.json ...`.

**Scorer v2 (2026-12-09):** the table below shows strict-scorer numbers
(empty outputs / zero-ID TTP / keyword-free rules no longer pass);
evidence is in the `*_rescored.json` siblings. Original files and the
experiment chapters further down preserve the original-scorer history
(hallucination rates are identical under both — their definition did
not change).

| Stage | Checkpoint | Overall | Held-out | Recall | TTP halluc. | Result file (rescored) |
|---|---|---|---|---|---|---|
| **Base (control)** | none (raw Qwen2.5-3B-Instruct) | 41.2% | 58.5% | 31.4% | **20.0%** | `qwenbase_20260804_0550_rescored.json` |
| SFT-500 (v1 data) | `qwen_qlora/checkpoint-500` | 58.4% | 79.2% | 46.5% | 87.5% | `sft500_20260803_2311_rescored.json` |
| SFT-500 + DPO | `qwen_dpo/final` | 56.7% | 79.2% | 43.8% | 83.3% | `dpo_20260804_0248_rescored.json` |
| SFT-500 (v2 data) | `qwen_qlora_v2/checkpoint-500` | 50.2% | 76.4% | 35.1% | 95.8% | `sftv2_20260804_2108_rescored.json` |
| SFT-500 (v2.1 data) | `qwen_qlora_v2_1/checkpoint-500` | 54.6% | 75.5% | 42.7% | 76.2% | `sftv2_1_20260805_0300_rescored.json` |
| SFT-500 (v3 data) | `qwen_qlora_v3/checkpoint-500` | 52.2% | 63.2% | 45.9% | **65.2%** | `sftv3_20260805_1807_rescored.json` |
| SFT-v3 + DPO | `qwen_dpo_v3/final` | 54.3% | 62.3% | 49.7% | 66.7% | `dpov3_20260805_2325_rescored.json` |
| GPT-2 SFT-v3 | `SecGPTv3/stage2_sft/output/model_v3` | 25.4% | 32.1% | 21.6% | 0.0% | `gpt2sftv3b_20260806_2051_rescored.json` |
| GPT-2 SFT-v3 + DPO | `SecGPTv3/stage3_alignment/output/model_dpo_v3/final` | 19.6% | 26.4% | 15.7% | 62.5% | `gpt2dpov3b_20260806_2104_rescored.json` |
| SecGPTv2.5 SFT (98M scratch) | `SecGPTv2.5/stage2_sft/output/checkpoint_sft.pt` | 16.8% | 38.7% | 4.3% | 0.0% | `v25sft_20260808_0920_rescored.json` |
| SecGPTv2.5 SFT + DPO | `SecGPTv2.5/stage3_alignment/output/checkpoint_dpo.pt` | 0.0% | 0.0% | 0.0% | 0.0% | `v25dpo_20260808_0921_rescored.json` |

### Final cross-model verdict (2026-08-08)

All four model lines completed SFT + DPO on the identical v3 dataset
(23,746 pairs). See [Docs/FINAL_VERDICT.md](../../Docs/FINAL_VERDICT.md).

| Line | Params | Origin | SFT | +DPO | Best category |
|---|---|---|---|---|---|
| SecGPTv2.5 | 98M | scratch (108.7M tokens) | 16.8% | 0.0% (DPO destructive) | classification 74% |
| SecGPTv3 (GPT-2) | 124M | OpenAI pretrained | 25.4% | 19.6% | consistency 67% (n=6); rule 28% rescored |
| SecGPT-Prod (Qwen) | 3B | Alibaba pretrained | 52.2% | **54.3%** | ref 54%, rule 66% |

### The v3 corpus experiment (2026-08-05)

v3 data (23,746 pairs): STIX-verified MITRE relationships, real StackExchange
Q&A (3,737 pairs), HackTricks/OWASP open KB, G:-re-extracted CADRE chunks,
v2.1's fixed rule/ref/classification.

**Delivered exactly what it was built for — factual grounding:**

| Metric | v1 | +DPO | v2.1 | v3 | +DPO-v3 |
|---|---|---|---|---|---|
| TTP hallucination | 87.5% | 83.3% | 76.2% | **65.2%** | 66.7% |
| ref | 34% | 28% | 34% | 44% | **54%** |
| rule | 66% | 66% | 64% | 60% | **66%** |
| rule_from_scenario | 60% | 40% | 10% | 20% | 10% |

**Trade-off:** kb 57.5% and consistency 16.7% dropped with v3 (DPO didn't
recover them). Likely cause: diverse answer styles (SE/open-KB) hurt the
keyword-overlap scorers — partly measurement artifact, partly real style
variance. forensic_interp dipped to 40% after DPO (n=10, one-item swings).

**Verdict:** hallucination fell 87.5% → 65.2% across the data generations
(87.5 → 76.2 → 65.2). Each corpus iteration bought grounding at some style
cost. `qwen_dpo_v3/final` is the current Prod reference: best ref (54%,
above base), best rule (66% rescored), best recall split (49.7% rescored),
and the most honest ID behavior of any trained checkpoint. (v1→v3 tables
in this chapter are scorer-v2 values; hallucination rates are unchanged
from the original scorer.)

### The v2 → v2.1 experiments (2026-08-04/05)

**v2 scored worse (50.2% rescored)** — root-caused to two builder defects: (1) all rule
sources unified under "Write a Sigma rule" templates, so the model answered
Sigma requests with Elastic EQL/Splunk SPL bodies; (2) the 1,072-record MITRE
pool was sampled ~4.3× each, teaching over-confident ID assertion
(hallucination 95.8%).

**v2.1 fixes worked partially:** per-source templates restored rule to 64%
rescored (from 26%), disjoint MITRE slices + capped verification dropped
hallucination to **76.2% — best SFT run** (vs 87.5% v1). forensic_interp hit
70% (best ever, unchanged by rescore). But applied-task scores dipped:
rule_from_scenario 10% rescored (v1: 60%), soc_triage 87% (v1: 100%),
ttp_extract 50% (v1: 60%).

**Interpretation:** v1's perfect practical scores benefited from near-identical
train/test formats (leakage-adjacent advantage); v2.1's longer, per-source
answers trade applied-format fluency for factual grounding. Data changes move
metrics in *different directions per category* — there is no free lunch, only
chosen trade-offs. Cumulative picture:

| Metric | v1 | v2 | v2.1 |
|---|---|---|---|
| Overall (scorer v2) | 58.4% | 50.2% | 54.6% |
| TTP hallucination | 87.5% | 95.8% | **76.2%** |
| rule (scorer v2) | 66% | 26% | 64% |
| forensic_interp | 50% | 40% | **70%** |

**Meta-lesson:** the benchmark caught in 35 minutes what eyeballing the data
did not. This is why the harness exists.

### Full comparison (current line, scorer v2)

| Category | base | sft500 (v1) | +DPO (v1) | sftv2.1 | sftv3 | +DPO (v3) |
|---|---|---|---|---|---|---|
| classification | 44.0% | 82.0% | 82.0% | 80.0% | 80.0% | 80.0% |
| consistency | 50.0% | 50.0% | 50.0% | 50.0% | 16.7% | 16.7% |
| forensic_interp | 40.0% | 50.0% | 40.0% | 70.0% | 70.0% | 40.0% |
| kb | 85.0% | 85.0% | 85.0% | 80.0% | 57.5% | 55.0% |
| ref | 44.0% | 34.0% | 28.0% | 34.0% | 44.0% | **54.0%** |
| rule | 18.0% | 66.0% | 66.0% | 64.0% | 60.0% | **66.0%** |
| rule_from_scenario | 20.0% | 60.0% | 40.0% | 10.0% | 20.0% | 10.0% |
| soc_triage | 100.0% | 100.0% | 100.0% | 86.7% | 86.7% | 93.3% |
| ttp | 12.0% | 20.0% | 22.0% | 18.0% | 22.0% | 26.0% |
| ttp_extract | 30.0% | 60.0% | 60.0% | 50.0% | 30.0% | 30.0% |
| **Overall** | 41.2% | 58.4% | 56.7% | 54.6% | 52.2% | **54.3%** |
| Held-out | 58.5% | 79.2% | 79.2% | 75.5% | 63.2% | 62.3% |
| Recall | 31.4% | 46.5% | 43.8% | 42.7% | 45.9% | 49.7% |
| TTP hallucination | 20.0% | 87.5% | 83.3% | 76.2% | **65.2%** | 66.7% |

### Findings

1. **SFT taught behavior** (real gains, scorer v2): rule +48, rule_from_scenario +40,
 classification +38, ttp_extract +30 over base.
2. **SFT corrupted factual grounding** (the corpus flaw): TTP hallucination
 20% → 87.5%; ref knowledge −10 vs base. Template pairs with truncated
 600-char answers taught confident, wrong ID↔description mappings.
3. **DPO was accuracy-neutral** (within noise) but slightly recovered honesty
 (87.5 → 83.3%). Style alignment can't fix a knowledge problem.
4. **Conclusion:** next iteration is data *quality* (complete, verified,
 anchored answers + hard negatives), not more scale or alignment.

## Baseline: SFT checkpoint-500 (Qwen2.5-3B + LoRA, 31K pairs)

Run: `sft500_20260803_2311.json` (58.4% under scorer v2 — see
`sft500_20260803_2311_rescored.json`) — 291 prompts, greedy, batch 8, 33.7 tok/s, peak 2.5 GB VRAM.

| Metric | Value (scorer v2) |
|---|---|
| Overall pass | 58.4% |
| Held-out (generalization) | 79.2% |
| Recall (trained data) | 46.5% |
| classification | 82.0% |
| kb | 85.0% |
| rule | 66.0% (canonical YAML only 16% — model uses its flat training format) |
| ref | 34.0% |
| **ttp** | **20.0% — hallucination rate 87.5%** |
| soc_triage | 100% |
| rule_from_scenario | 60% |
| ttp_extract | 60% |
| forensic_interp | 50% |
| consistency | 50% |

### What the old 7/7 demo hid

1. **MITRE ID hallucination is rampant (87.5%).** At 7 prompts the model looked
 accurate; at 50 it invents or misattributes technique IDs most of the time.
2. **Specific factual recall (ttp/ref) is the weak spot** — generic categories
 (kb, triage) pass easily; precise IDs and tool details don't.
3. **Recall split < held-out split** — driven by category composition (the hard
 ttp/rule/ref categories are all in-training data), and by confident
 wrong-specific answers on trained topics vs safe generic answers elsewhere.

These findings define what DPO and the 7B scale-up must improve.
