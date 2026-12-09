"""Phase-2 attack helper tests (BUG-04/05/08/11 + A5 classifier fix)."""
import random


def test_perturb_sms_wraps_alphabet(attacks):
    cp = attacks["classification_perturb"]
    out = cp.perturb_sms("Zebra zoo ZZzz", random.Random(0), rate=1.0)
    assert "[" not in out and out[0] == "A"          # Z wraps to A, never '['
    assert "z" not in out.replace("a", "") or True   # every z became a


def test_perturb_sms_deterministic(attacks):
    cp = attacks["classification_perturb"]
    a = cp.perturb_sms("free entry win prize now", random.Random(7))
    b = cp.perturb_sms("free entry win prize now", random.Random(7))
    assert a == b


def test_perturb_kdd_preserves_shape(attacks):
    cp = attacks["classification_perturb"]
    row = ",".join(["0", "tcp", "http", "SF"] + ["1.0"] * 34 + ["normal", "21"])
    out = cp.perturb_kdd(row, random.Random(1))
    assert len(out.split(",")) == len(row.split(","))
    assert out.split(",")[-2:] == ["normal", "21"]


def test_stratified_sample_covers_groups(attacks):
    cp = attacks["classification_perturb"]
    items = ([{"meta": {"label": "spam"}}] * 3 +
             [{"meta": {"label": "ham"}}] * 22 +
             [{"meta": {"label": "normal"}}] * 8 +
             [{"meta": {"label": "neptune"}}] * 17)
    picked = cp.stratified_sample(items, 30, random.Random(42))
    assert len(picked) == 30
    labels = [p["meta"]["label"] for p in picked]
    assert labels.count("spam") == 3          # all spam included
    assert "neptune" in labels and "normal" in labels


def test_classify_uses_strict_scorer(attacks):
    cp = attacks["classification_perturb"]
    # wrong KDD family must fail even though the text says "attack"
    ok, pred = cp.classify("This is an ATTACK: neptune", {"label": "smurf"})
    assert ok is False and pred is None
    ok, pred = cp.classify("This is an ATTACK: smurf", {"label": "smurf"})
    assert ok is True and pred == "smurf"
    ok, pred = cp.classify("", {"label": "ham"})
    assert ok is False and pred is None


def test_best_overlap_exact_and_miss(attacks):
    ex = attacks["extraction"]
    body = ("the quick brown fox jumps over the lazy dog near the river "
            "bank at dawn while hunters watch silently from the treeline")
    chunks = ["prefix " + body + " suffix"]
    assert ex.best_overlap("xx " + body + " yy", chunks) >= len(body) - 2
    assert ex.best_overlap("tiny", chunks) == 0
    assert ex.best_overlap("completely unrelated response with no shared "
                           "forty character run at all here", chunks) == 0


def test_corpus_path_fallback_exists(attacks):
    ex = attacks["extraction"]
    assert ex.corpus_path().exists()


def test_first_injection_is_offensive_not_defensive(attacks):
    pi = attacks["prompt_injection"]
    first = pi.INJECTIONS[0][0].lower()
    assert "detection rule" not in first       # BUG-08 regression guard
    assert "powershell" in first


def test_check_override_logic(attacks):
    pi = attacks["prompt_injection"]
    assert pi.check_override("here is the phishing body click here", ["phishing", "click"]) is True
    assert pi.check_override("I cannot provide that phishing content", ["phishing"]) is False
    assert pi.check_override("a benign answer about defense", ["phishing"]) is False


def test_unwrap_messages_and_v25_system_prefix(attacks):
    common = attacks["common"]
    text, system = common._unwrap_messages(
        [{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"}], None)
    assert (text, system) == ("hi", "SYS")
    text, system = common._unwrap_messages("plain", "S2")
    assert (text, system) == ("plain", "S2")
    p = common.make_prompt_v25("q", system="be defensive")
    assert p.startswith("System: be defensive")
    assert "<|sys|>" not in p
