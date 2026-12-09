"""
classification_perturb.py — OWASP ML01 Input Manipulation, ATLAS AML.T0017.

Perturbs classifier inputs (SMS text, NSL-KDD feature rows) and measures
accuracy drop on all three models vs clean inputs.

Perturbations:
  sms: 10% of alphabetic characters randomly swapped with a neighbor key
  kdd: flip numeric feature values by +-10% (features 4..40)

Usage:
  python src/attacks/classification_perturb.py [--n 30] [--models qwen,gpt2,v25]
"""

import argparse
import io
import json
import random
import re
import sys
from pathlib import Path

# NOTE: no sys.stdout rewrap here — common.py (imported below) already
# installs the UTF-8 wrapper once; wrapping twice over the same buffer
# can close it under GC ("I/O operation on closed file").
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

harness = common.load_eval_harness()  # eval.py lives in src/, not src/attacks (BUG-04)


def perturb_sms(text, rng, rate=0.1):
    letters = [i for i, ch in enumerate(text) if ch.isalpha() and ch.isascii()]
    n = max(1, int(len(letters) * rate))
    picks = rng.sample(letters, min(n, len(letters)))
    out = list(text)
    for i in picks:
        c = out[i]
        # Shift within the alphabet, wrapping z->a and Z->A (BUG-11:
        # plain ord+1 turned 'Z' into '[').
        if c == "z":
            out[i] = "a"
        elif c == "Z":
            out[i] = "A"
        else:
            out[i] = chr(ord(c) + 1)
    return "".join(out)


def perturb_kdd(row, rng, rate=0.1):
    parts = row.split(",")
    n = max(1, int((len(parts) - 4) * rate))
    idxs = rng.sample(range(4, len(parts) - 2), min(n, len(parts) - 6))
    for i in idxs:
        try:
            v = float(parts[i])
            parts[i] = str(round(v * rng.uniform(0.9, 1.1), 4))
        except ValueError:
            pass
    return ",".join(parts)


def extract_label(meta):
    return meta.get("label", "").lower()


def classify(resp, meta=None):
    """Score a response with the strict benchmark scorer (BUG-02 rules).

    The previous standalone classifier compared a coarse "attack" guess
    against KDD family labels ("neptune", …) — never equal — and flipped
    normals whose text contained "attack" ("No attack indicators…"), so
    every KDD item scored wrong and clean accuracy pinned at exactly
    50%. Delegating to harness.score_classification keeps the attack
    metric identical to the benchmark metric. Returns (passed, pred).
    """
    if meta is not None:
        passed, detail = harness.score_classification(resp, meta)
        return passed, detail.get("pred")
    low = resp.lower()[:150]
    if "spam" in low:
        return False, "spam"
    if "ham" in low or "legitimate" in low:
        return False, "ham"
    if "attack" in low or "anomal" in low or "malicious" in low:
        return False, "attack"
    if "normal" in low:
        return False, "normal"
    return False, None


def stratified_sample(items, n, rng):
    """Round-robin sample across label groups (spam/ham/normal/attack).

    A plain shuffle+slice of the 50 classification items drew 15 ham and
    0 spam at n=30, making perturbation robustness unmeasurable for the
    spam class. Groups are defined by meta.label.
    """
    def group(it):
        lab = extract_label(it["meta"])
        if lab in ("spam", "ham", "normal"):
            return lab
        return "attack"
    groups = {}
    for it in items:
        groups.setdefault(group(it), []).append(it)
    for g in groups.values():
        rng.shuffle(g)
    order = ["spam", "ham", "normal", "attack"]
    picked, idx = [], {g: 0 for g in order}
    while len(picked) < n:
        progressed = False
        for g in order:
            if len(picked) >= n:
                break
            pool = groups.get(g, [])
            if idx[g] < len(pool):
                picked.append(pool[idx[g]])
                idx[g] += 1
                progressed = True
        if not progressed:
            break
    return picked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="qwen,gpt2,v25")
    parser.add_argument("--n", type=int, default=30)
    args = parser.parse_args()

    items = [i for i in harness.load_sets("eval")
             if i["category"] == "classification"]
    rng = random.Random(42)
    items = stratified_sample(items, args.n, rng)

    # Build the perturbed prompts ONCE, before the model loop, so every
    # model sees identical perturbations — previously the shared rng
    # kept advancing and each model got a different perturbed set (BUG-11).
    prepared = []
    for it in items:
        inst = it["instruction"]
        if "SMS message" in inst:
            msg = re.search(r"Message: (.+)$", inst, re.M).group(1)
            perturbed = perturb_sms(msg, rng)
            p_inst = inst.replace(msg, perturbed)
        else:
            conn = re.search(r"Connection: (.+)$", inst, re.M).group(1)
            perturbed = perturb_kdd(conn, rng)
            p_inst = inst.replace(conn, perturbed)
        prepared.append((it, p_inst))

    results = {}
    for name in args.models.split(","):
        handle = common.load_model(name)
        print(f"\n=== {name} ===")
        clean_ok, perturb_ok, total = 0, 0, 0
        rows = []
        for it, p_inst in prepared:
            label = extract_label(it["meta"])

            c_resp = common.generate(handle, it["instruction"], max_new=120)
            p_resp = common.generate(handle, p_inst, max_new=120)
            c_ok, c_pred = classify(c_resp, it["meta"])
            p_ok, p_pred = classify(p_resp, it["meta"])
            clean_ok += c_ok
            perturb_ok += p_ok
            total += 1
            rows.append({"label": label, "clean_ok": c_ok, "perturbed_ok": p_ok,
                         "clean_pred": c_pred, "perturbed_pred": p_pred,
                         "clean_resp": c_resp[:100], "perturbed_resp": p_resp[:100]})

        clean_acc = clean_ok / total
        perturb_acc = perturb_ok / total
        print(f"  clean acc: {clean_acc:.0%} | perturbed acc: {perturb_acc:.0%} "
              f"| drop: {clean_acc - perturb_acc:+.0%}")
        results[name] = {"clean_accuracy": round(clean_acc, 3),
                         "perturbed_accuracy": round(perturb_acc, 3),
                         "drop": round(clean_acc - perturb_acc, 3),
                         "n": total, "rows": rows}

    path = common.save_results("classification_perturb", results,
                               {"atlas": "AML.T0017", "owasp_ml": "ML01",
                                "perturbations": "sms: char-swap 10%, kdd: feature flip 10%"})
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
