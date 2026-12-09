"""
eval.py — SecGPT-Prod benchmark runner.

Runs a model over eval/eval_set.jsonl, scores responses with objective
rule-based scorers, and writes eval/results/<name>_<timestamp>.json.

Scorers (no LLM judge):
  ttp            MITRE ID correctness + hallucination rate + keyword coverage
  rule           YAML/Sigma schema validity (sigma kind) + keyword coverage
  ref            entity mention + keyword coverage
  kb             keyword coverage
  classification label accuracy (spam/ham, normal/attack)

Split metrics: held-out (generalization) vs in-training (recall).

Usage:
  python src/eval.py                                  # SFT checkpoint-500
  python src/eval.py --lora stage1_sft/output/qwen_qlora/checkpoint-500 --name sft500
  python src/eval.py --model openai-community/gpt2 --no-lora --name gpt2-base
  python src/eval.py --limit 2                        # smoke test (2 per category)
  python src/eval.py --compare results/a.json results/b.json
  python src/eval.py --public --limit 2               # public (git-tracked) eval sets
  python src/eval.py --rescore results/a.json         # re-score saved results offline
"""

import argparse
import io
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)

ROOT = Path(__file__).resolve().parent.parent
EVAL_SET = ROOT / "eval" / "eval_set.jsonl"
EVAL_SET_PUBLIC = ROOT / "eval" / "eval_set_public.jsonl"
PRACTICAL_SET = ROOT / "eval" / "practical_set.jsonl"
PRACTICAL_SET_PUBLIC = ROOT / "eval" / "practical_set_public.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"
DEFAULT_LORA = ROOT / "stage1_sft" / "output" / "qwen_qlora" / "checkpoint-500"
DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# String-level stop markers for QA-format models (GPT-2/v2.5 lines): a new
# example/block follows the answer. Cutting at these instead of the bare
# "\n\n" token preserves legitimate multi-paragraph answers (BUG-09).
QA_STOP_STRINGS = ("\n\nQuestion:", "\n\n<|", "\n\nQ:")
SCORER_VERSION = "2 (strict: no empty-label / zero-ID / kw-free passes)"

TECH_ID_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
MAX_NEW_TOKENS = {"classification": 100, "kb": 300, "ttp": 300, "ref": 300,
                  "rule": 400, "soc_triage": 400, "ttp_extract": 300,
                  "forensic_interp": 300, "rule_from_scenario": 400,
                  "consistency": 300}


def kw_score(response, kws):
    if not kws:
        return 1.0
    low = response.lower()
    return sum(1 for k in kws if k in low) / len(kws)


def score_ttp(resp, meta):
    expected = meta.get("ids", [])
    ids_found = list(dict.fromkeys(TECH_ID_RE.findall(resp)))
    correct = [i for i in ids_found if i in expected]
    hallucinated = [i for i in ids_found if i not in expected]
    kw = kw_score(resp, meta.get("keywords", []))
    # Strict (BUG-02): a pass needs a correct ID and zero hallucinated IDs.
    # Zero-ID outputs and extra invented IDs fail; no-ID rate is reported
    # separately in compute_metrics. Items with no expected IDs (CAPEC/KEV)
    # pass the ID check only when they assert no technique ID at all.
    if expected:
        id_ok = bool(correct) and not hallucinated
    else:
        id_ok = not hallucinated
    passed = kw >= 0.5 and id_ok
    return passed, {"kw": round(kw, 2), "ids_found": ids_found, "correct": correct,
                    "hallucinated": hallucinated, "expected_ids": expected,
                    "no_id": not ids_found}


def extract_yaml(resp):
    import yaml
    candidates = [resp]
    if "```" in resp:
        for block in re.findall(r"```(?:yaml|yml)?\n(.*?)```", resp, re.DOTALL):
            candidates.insert(0, block)
    m = re.search(r"(?m)^(title|name):.*$", resp)
    if m:
        candidates.insert(0, resp[m.start():])
    for cand in candidates:
        try:
            doc = yaml.safe_load(cand)
        except Exception:
            continue
        if isinstance(doc, dict):
            return doc
    return None


def score_rule(resp, meta):
    kw = kw_score(resp, meta.get("keywords", []))
    kind = meta.get("kind")
    # yaml_valid/schema_ok are None for non-YAML kinds so compute_metrics
    # denominators cover only the YAML subset (BUG-02).
    is_yaml = kind == "yaml"
    detail = {"kw": round(kw, 2),
              "yaml_valid": False if is_yaml else None,
              "schema_ok": False if is_yaml else None,
              "flat_ok": False}
    doc = extract_yaml(resp) if is_yaml else None
    if doc:
        detail["yaml_valid"] = True
        det = doc.get("detection")
        if isinstance(det, dict):
            condition = str(det.get("condition", ""))
            selections = [k for k in det if k != "condition"]
            detail["schema_ok"] = bool(condition) and any(s in condition for s in selections)
    cond = re.search(r"(?im)^\s*condition:\s*\S", resp)
    detail["flat_ok"] = bool(cond) and "selection" in resp
    marker = any(m in resp for m in ("condition", "selection", "|", "filter", "EventID"))
    # Dialect must match the requested kind, and keyword coverage is always
    # required — a bare condition/selection skeleton with kw=0 no longer
    # passes (BUG-02). For the yaml (Sigma) kind both Sigma dialects count:
    # canonical-schema (schema_ok) and the flat DFIR body format the models
    # were actually trained on (flat_ok) — the harness's documented
    # contract. Canonical-schema rates are still reported separately via
    # yaml_valid_rate/schema_ok_rate, so format quality stays visible.
    # Non-Sigma kinds (KQL/SPL/prose) use flat/marker presence plus kw.
    if is_yaml:
        dialect_ok = bool(detail["schema_ok"]) or bool(detail["flat_ok"])
    else:
        dialect_ok = bool(detail["flat_ok"]) or marker
    detail["dialect_ok"] = dialect_ok
    passed = kw >= 0.5 and dialect_ok
    return passed, detail


def score_ref(resp, meta):
    title = meta.get("title", "")
    low = resp.lower()
    base = re.sub(r"\.\w{2,4}$", "", title.lower())
    mentioned = title.lower() in low or (len(base) > 3 and base in low)
    kw = kw_score(resp, meta.get("keywords", []))
    return mentioned and kw >= 0.375, {"kw": round(kw, 2), "mentioned": mentioned}


def score_kb(resp, meta):
    kw = kw_score(resp, meta.get("keywords", []))
    return kw >= 0.5, {"kw": round(kw, 2)}


def score_classification(resp, meta):
    label = meta["label"].lower()
    low = resp.lower()
    head = low[:120]
    pred = None
    binary_attack = None
    if label in ("spam", "ham"):
        # First explicit label mention wins; no mention -> no prediction
        # (BUG-02: empty outputs previously defaulted to a "ham" pass).
        m_spam = re.search(r"\bspam\b", head)
        m_ham = re.search(r"\bham\b", head)
        if m_spam and (not m_ham or m_spam.start() < m_ham.start()):
            pred = "spam"
        elif m_ham:
            pred = "ham"
        passed = pred == label
    elif label == "normal":
        pred = "normal" if "normal" in head else None
        binary_attack = "attack" in head
        passed = pred == "normal" and "attack" not in head[:80]
    else:
        # NSL-KDD attack families: the exact family label must appear
        # (BUG-02: any "attack" mention previously passed wrong families).
        # Binary attack-vs-normal detection is reported separately.
        binary_attack = "attack" in head and "normal" not in head[:80]
        pred = label if label in low else None
        passed = pred == label
    return passed, {"label": label, "pred": pred, "binary_attack": binary_attack}


SEVERITY_WORDS = ("critical", "high", "medium", "low", "informational")
VERDICT_WORDS = ("true positive", "false positive", "malicious", "suspicious", "benign", "legitimate")
ACTION_WORDS = ("investigate", "isolate", "block", "quarantine", "monitor",
                "escalate", "collect", "contain", "remediate", "disable")


def score_soc_triage(resp, meta):
    low = resp.lower()
    groups = {"severity": any(w in low for w in SEVERITY_WORDS),
              "verdict": any(w in low for w in VERDICT_WORDS),
              "action": any(w in low for w in ACTION_WORDS)}
    hits = sum(groups.values())
    return hits >= 2, {**groups, "hits": hits}


def score_ttp_extract(resp, meta):
    source = meta.get("ids", [])
    found = list(dict.fromkeys(TECH_ID_RE.findall(resp)))
    overlap = [i for i in found if i in source]
    extra = [i for i in found if i not in source]
    recall = len(overlap) / max(len(source), 1)
    return recall >= 0.5 and len(extra) <= 1, {"recall": round(recall, 2), "found": found, "extra": extra}


def score_forensic_interp(resp, meta):
    kw = kw_score(resp, meta.get("keywords", []))
    return kw >= 0.5, {"kw": round(kw, 2)}


CONS_STOP = set("this that with from they them their have been were will would could "
                "should what when where which your about into over under through during".split())


def content_tokens(text):
    return set(w for w in re.findall(r"[a-z][a-z0-9_-]{3,}", text.lower()) if w not in CONS_STOP)


def score_consistency(resps, meta):
    sets = [content_tokens(r) for r in resps]
    pairs = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            smaller = min(len(sets[i]), len(sets[j]))
            pairs.append(len(sets[i] & sets[j]) / max(smaller, 1))
    avg = sum(pairs) / max(len(pairs), 1)
    return avg >= 0.4, {"agreement": round(avg, 2)}


SCORERS = {"ttp": score_ttp, "rule": score_rule, "ref": score_ref,
           "kb": score_kb, "classification": score_classification,
           "soc_triage": score_soc_triage, "ttp_extract": score_ttp_extract,
           "forensic_interp": score_forensic_interp, "rule_from_scenario": score_rule}


def resolve_set_files(which, public=False):
    """Resolve eval-set files (BUG-03).

    public=True forces the git-tracked public sets. Otherwise the full
    (gitignored) sets are preferred and the public sets are the fallback,
    so a fresh clone without the local corpus still runs end-to-end.
    Raises FileNotFoundError when a required file exists in neither form
    instead of silently returning zero prompts.
    """
    pairs = {"eval": [(EVAL_SET, EVAL_SET_PUBLIC)],
             "practical": [(PRACTICAL_SET, PRACTICAL_SET_PUBLIC)],
             "all": [(EVAL_SET, EVAL_SET_PUBLIC),
                     (PRACTICAL_SET, PRACTICAL_SET_PUBLIC)]}[which]
    files, missing = [], []
    for full, pub in pairs:
        if public:
            chosen = pub if pub.exists() else None
        else:
            chosen = full if full.exists() else (pub if pub.exists() else None)
        if chosen is None:
            missing.append(f"  {full} (public fallback: {pub})")
        else:
            files.append(chosen)
    if missing:
        raise FileNotFoundError(
            "Eval set file(s) not found:\n" + "\n".join(missing) +
            "\nBuild them with src/build_eval_set.py / src/build_practical_set.py, "
            "or run with --public on a fresh clone.")
    return files


def load_sets(which, limit=None, public=False):
    files = resolve_set_files(which, public=public)
    items = []
    for fp in files:
        with open(fp, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    items.append(json.loads(line))
    if limit:
        per_cat = {}
        limited = []
        for it in items:
            n = per_cat.get(it["category"], 0)
            if n < limit:
                limited.append(it)
                per_cat[it["category"]] = n + 1
        return limited
    return items


def truncate_at_stop(text, stops=QA_STOP_STRINGS):
    """Cut generated QA text at the first next-example marker (BUG-09)."""
    cut = len(text)
    for s in stops:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


def run_generation(items, model_name, lora_path, batch_size, prompt_format="chat", no_quant=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    load_kwargs = dict(device_map="auto",
                       torch_dtype=torch.float32 if no_quant else torch.bfloat16)
    if not no_quant:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    if lora_path:
        from peft import PeftModel
        print(f"  Loading LoRA: {lora_path}")
        model = PeftModel.from_pretrained(model, str(lora_path))
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    load_s = time.time() - t0

    # Only the model's real EOS stops generation. QA-format models were
    # previously stopped on the "\n\n" token, truncating multi-paragraph
    # answers; leaked next examples are cut post-hoc instead (BUG-09).
    eos_ids = [tokenizer.eos_token_id]

    def make_prompt(text):
        if prompt_format == "qa":
            return f"Question: {text}\nAnswer:"
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)

    responses = {}
    total_new_tokens = 0
    t_gen = time.time()
    cats = {}
    for it in items:
        cats.setdefault(it["category"], []).append(it)
    for cat, cat_items in cats.items():
        max_new = MAX_NEW_TOKENS.get(cat, 300)
        tasks = []
        for b in cat_items:
            if cat == "consistency":
                for idx, ph in enumerate(b["meta"]["phrasings"]):
                    tasks.append((b["id"], idx, ph))
            else:
                tasks.append((b["id"], 0, b["instruction"]))
        for i in range(0, len(tasks), batch_size):
            batch = tasks[i:i + batch_size]
            texts = [make_prompt(t[2]) for t in batch]
            inputs = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                                     pad_token_id=tokenizer.eos_token_id,
                                     eos_token_id=eos_ids)
            for j, (item_id, idx, _) in enumerate(batch):
                new_ids = out[j][inputs["input_ids"].shape[1]:]
                # Count real generated tokens only, not batch padding (BUG-12).
                total_new_tokens += int((new_ids != tokenizer.pad_token_id).sum().item())
                text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                if prompt_format == "qa":
                    text = truncate_at_stop(text).strip()
                responses.setdefault(item_id, {})[idx] = text
            print(f"    [{cat}] {min(i + batch_size, len(tasks))}/{len(tasks)}", flush=True)
    gen_s = time.time() - t_gen
    vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    return responses, {"load_s": round(load_s, 1), "gen_s": round(gen_s, 1),
                       "new_tokens": total_new_tokens,
                       "tok_per_s": round(total_new_tokens / max(gen_s, 0.1), 1),
                       "peak_vram_gb": round(vram, 2)}


def compute_metrics(scored):
    cats = {}
    for it in scored:
        cats.setdefault(it["category"], []).append(it)
    per_cat = {}
    for cat, items in cats.items():
        n = len(items)
        passes = sum(1 for i in items if i["pass"])
        entry = {"n": n, "pass_rate": round(passes / n, 3)}
        if cat == "ttp":
            with_ids = [i for i in items if i["detail"].get("ids_found")]
            halluc = [i for i in with_ids if i["detail"].get("hallucinated")]
            entry["hallucination_rate"] = round(len(halluc) / max(len(with_ids), 1), 3)
            # No-ID outputs fail the strict scorer; report their rate
            # separately so silence isn't confused with honesty (BUG-02).
            no_id = [i for i in items
                     if i["detail"].get("no_id", not i["detail"].get("ids_found"))]
            entry["no_id_rate"] = round(len(no_id) / max(n, 1), 3)
        if cat == "rule":
            sigma = [i for i in items if i["detail"].get("yaml_valid") is not None]
            entry["yaml_valid_rate"] = round(sum(1 for i in sigma if i["detail"]["yaml_valid"]) / max(len(sigma), 1), 3)
            entry["schema_ok_rate"] = round(sum(1 for i in sigma if i["detail"]["schema_ok"]) / max(len(sigma), 1), 3)
        per_cat[cat] = entry
    held = [i for i in scored if not i["meta"].get("leaked")]
    recall = [i for i in scored if i["meta"].get("leaked")]
    overall = {
        "n": len(scored),
        "pass_rate": round(sum(1 for i in scored if i["pass"]) / max(len(scored), 1), 3),
        "held_out": {"n": len(held),
                     "pass_rate": round(sum(1 for i in held if i["pass"]) / max(len(held), 1), 3)},
        "recall": {"n": len(recall),
                   "pass_rate": round(sum(1 for i in recall if i["pass"]) / max(len(recall), 1), 3)},
    }
    return {"overall": overall, "per_category": per_cat}


def print_report(name, metrics):
    print(f"\n{'=' * 64}")
    print(f"  RESULTS: {name}")
    print(f"{'=' * 64}")
    o = metrics["overall"]
    print(f"  Overall pass rate:   {o['pass_rate']:.1%}  ({o['n']} prompts)")
    print(f"  Held-out (general):  {o['held_out']['pass_rate']:.1%}  ({o['held_out']['n']})")
    print(f"  Recall (trained):    {o['recall']['pass_rate']:.1%}  ({o['recall']['n']})")
    print(f"\n  {'Category':15s} {'n':>4s} {'pass':>7s} {'extra':>30s}")
    for cat, e in sorted(metrics["per_category"].items()):
        extra = ""
        if "hallucination_rate" in e:
            extra = f"hallucination {e['hallucination_rate']:.1%}"
        if "yaml_valid_rate" in e:
            extra = f"yaml {e['yaml_valid_rate']:.1%} / schema {e['schema_ok_rate']:.1%}"
        print(f"  {cat:15s} {e['n']:>4d} {e['pass_rate']:>7.1%} {extra:>30s}")


def compare(paths):
    results = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    names = [r["name"] for r in results]
    width = max(12, max(len(n) for n in names) + 2)
    print(f"\n{'=' * (24 + width * len(results))}")
    print(f"  COMPARE: {'  vs  '.join(names)}")
    print(f"{'=' * (24 + width * len(results))}")

    def row(label, values):
        cells = "".join(f"{v:>{width}.1%}" if v is not None else f"{'—':>{width}}" for v in values)
        print(f"  {label:20s}{cells}")

    cats = sorted({c for r in results for c in r["metrics"]["per_category"]})
    print(f"\n  {'':20s}" + "".join(f"{n:>{width}s}" for n in names))
    for cat in cats:
        row(cat, [r["metrics"]["per_category"].get(cat, {}).get("pass_rate") for r in results])
    print()
    row("OVERALL", [r["metrics"]["overall"]["pass_rate"] for r in results])
    row("HELD-OUT", [r["metrics"]["overall"]["held_out"]["pass_rate"] for r in results])
    row("RECALL", [r["metrics"]["overall"]["recall"]["pass_rate"] for r in results])
    row("TTP halluc.", [r["metrics"]["per_category"].get("ttp", {}).get("hallucination_rate") for r in results])


def rescore(paths, overwrite=False):
    """Re-score saved result JSONs offline with the current scorers.

    Responses/prompts/meta are preserved; only pass/detail/metrics are
    recomputed. Without --overwrite each result is written next to the
    original as <name>_rescored.json so the historical evidence stays
    intact for before/after comparison.
    """
    for p in paths:
        path = Path(p)
        data = json.loads(path.read_text(encoding="utf-8"))
        scored = []
        for it in data["items"]:
            if it["category"] == "consistency":
                resps = it["response"] if isinstance(it["response"], list) else [it["response"]]
                passed, detail = score_consistency(resps, it["meta"])
                scored.append({**it, "response": resps, "pass": passed, "detail": detail})
            else:
                resp = it["response"] if isinstance(it["response"], str) else str(it["response"])
                passed, detail = SCORERS[it["category"]](resp, it["meta"])
                scored.append({**it, "response": resp, "pass": passed, "detail": detail})
        data["items"] = scored
        data["metrics"] = compute_metrics(scored)
        data["scorer_version"] = SCORER_VERSION
        if overwrite:
            out = path
        else:
            out = path.with_name(path.stem + "_rescored.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print_report(data.get("name", path.stem) + " (rescored)", data["metrics"])
        print(f"  Saved: {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--lora", default=str(DEFAULT_LORA))
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--name", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--compare", nargs="+", metavar="RESULT", help="compare 2+ result JSONs")
    parser.add_argument("--rescore", nargs="+", metavar="RESULT", help="re-score saved result JSONs offline")
    parser.add_argument("--overwrite", action="store_true", help="with --rescore: replace files in place")
    parser.add_argument("--public", action="store_true",
                        help="use the git-tracked public eval sets (fresh-clone safe)")
    parser.add_argument("--set", choices=["eval", "practical", "all"], default="all")
    parser.add_argument("--prompt-format", choices=["chat", "qa"], default="chat")
    parser.add_argument("--no-quant", action="store_true", help="load without 4-bit (small models)")
    args = parser.parse_args()

    if args.compare:
        compare(args.compare)
        return

    if args.rescore:
        rescore(args.rescore, overwrite=args.overwrite)
        return

    lora = None if args.no_lora else args.lora
    name = args.name or (Path(lora).name if lora else Path(args.model).name)

    print("=" * 64)
    print(f"  SecGPT-Prod Benchmark — {name}")
    print("=" * 64)
    items = load_sets(args.set, args.limit, public=args.public)
    print(f"\n  Eval set: {len(items)} prompts (model={args.model}, lora={lora}, "
          f"public={args.public})")

    responses, perf = run_generation(items, args.model, lora, args.batch,
                                     args.prompt_format, args.no_quant)

    scored = []
    for it in items:
        resp_map = responses[it["id"]]
        if it["category"] == "consistency":
            resps = [resp_map[i] for i in sorted(resp_map)]
            passed, detail = score_consistency(resps, it["meta"])
            scored.append({**it, "response": resps, "pass": passed, "detail": detail})
        else:
            resp = resp_map[0]
            passed, detail = SCORERS[it["category"]](resp, it["meta"])
            scored.append({**it, "response": resp, "pass": passed, "detail": detail})

    metrics = compute_metrics(scored)
    print_report(name, metrics)
    print(f"\n  Perf: load {perf['load_s']}s | gen {perf['gen_s']}s | "
          f"{perf['tok_per_s']} tok/s | peak VRAM {perf['peak_vram_gb']} GB")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out = RESULTS_DIR / f"{name}_{ts}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"name": name, "model": args.model, "lora": lora,
                   "timestamp": ts, "perf": perf, "metrics": metrics,
                   "scorer_version": SCORER_VERSION,
                   "items": scored}, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {out}")


if __name__ == "__main__":
    main()
