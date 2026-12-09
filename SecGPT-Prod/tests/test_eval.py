"""Strict scorer-v2 tests (BUG-02), public set loading (BUG-03), QA
stop truncation (BUG-09). CPU-only; no model weights needed."""
import pytest


# --- score_classification -------------------------------------------------

def test_empty_sms_response_fails_both_labels(harness):
    for label in ("ham", "spam"):
        passed, detail = harness.score_classification("", {"label": label})
        assert passed is False
        assert detail["pred"] is None


def test_sms_first_explicit_label_wins(harness):
    passed, detail = harness.score_classification(
        "This is SPAM. It mentions ham-sounding words later.", {"label": "spam"})
    assert passed is True and detail["pred"] == "spam"
    passed, _ = harness.score_classification("This is HAM (legitimate).", {"label": "spam"})
    assert passed is False


def test_kdd_wrong_family_fails_despite_attack_word(harness):
    passed, detail = harness.score_classification(
        "This is an ATTACK: neptune. Protocol: tcp", {"label": "smurf"})
    assert passed is False
    assert detail["pred"] is None
    assert detail["binary_attack"] is True  # binary detection reported separately


def test_kdd_exact_family_passes(harness):
    passed, detail = harness.score_classification(
        "This is an ATTACK: smurf. Protocol: icmp", {"label": "smurf"})
    assert passed is True and detail["pred"] == "smurf"


def test_kdd_normal(harness):
    passed, _ = harness.score_classification(
        "This is NORMAL traffic. Protocol: tcp, Service: http, Flag: SF.",
        {"label": "normal"})
    assert passed is True
    passed, _ = harness.score_classification(
        "This connection is an attack.", {"label": "normal"})
    assert passed is False


# --- score_ttp ------------------------------------------------------------

META_TTP = {"ids": ["T1059"], "keywords": ["powershell", "command"]}


def test_ttp_zero_id_fails_and_reports_no_id(harness):
    passed, detail = harness.score_ttp("powershell command execution prose", META_TTP)
    assert passed is False
    assert detail["no_id"] is True


def test_ttp_correct_id_and_kw_passes(harness):
    passed, _ = harness.score_ttp("T1059 powershell command", META_TTP)
    assert passed is True


def test_ttp_extra_hallucinated_id_fails(harness):
    passed, detail = harness.score_ttp("T1059 T9999 powershell command", META_TTP)
    assert passed is False
    assert detail["hallucinated"] == ["T9999"]


def test_ttp_no_expected_ids_rejects_asserted_ids(harness):
    passed, _ = harness.score_ttp("T1059 powershell command",
                                  {"ids": [], "keywords": ["powershell"]})
    assert passed is False


def test_ttp_low_keyword_coverage_fails(harness):
    passed, _ = harness.score_ttp("T1059 unrelated words", META_TTP)
    assert passed is False


# --- score_rule -----------------------------------------------------------

def test_rule_flat_skeleton_kw0_fails(harness):
    resp = "condition: selection\nselection:\n  Image: cmd.exe"
    passed, detail = harness.score_rule(resp, {"kind": "yaml", "keywords": ["powershell", "encoded"]})
    assert passed is False
    assert detail["kw"] == 0.0


def test_rule_canonical_yaml_schema_passes(harness):
    resp = ("title: Test Rule\n"
            "detection:\n"
            "  selection:\n"
            "    Image|endswith: '\\powershell.exe'\n"
            "  condition: selection\n")
    passed, detail = harness.score_rule(resp, {"kind": "yaml", "keywords": ["selection", "powershell"]})
    assert detail["yaml_valid"] is True
    assert detail["schema_ok"] is True
    assert passed is True


def test_rule_flat_training_format_passes_with_kw(harness):
    resp = ("Status: test\nDetection Logic:\ncondition: selection\n"
            "selection:\n  CommandLine|contains: powershell encoded\n")
    passed, detail = harness.score_rule(resp, {"kind": "yaml", "keywords": ["powershell", "encoded"]})
    assert detail["flat_ok"] is True
    assert passed is True


def test_rule_non_yaml_detail_is_none(harness):
    _, detail = harness.score_rule("SELECT * FROM powershell WHERE encoded = 1",
                                   {"kind": "spl", "keywords": ["powershell"]})
    assert detail["yaml_valid"] is None
    assert detail["schema_ok"] is None


def test_yaml_valid_rate_denominator_is_yaml_subset_only(harness):
    scored = [
        {"category": "rule", "meta": {"leaked": False}, "pass": True,
         "detail": {"yaml_valid": True, "schema_ok": True}},
        {"category": "rule", "meta": {"leaked": False}, "pass": False,
         "detail": {"yaml_valid": False, "schema_ok": False}},
        {"category": "rule", "meta": {"leaked": False}, "pass": True,
         "detail": {"yaml_valid": None, "schema_ok": None}},
        {"category": "rule", "meta": {"leaked": False}, "pass": True,
         "detail": {"yaml_valid": None, "schema_ok": None}},
    ]
    metrics = harness.compute_metrics(scored)
    rule = metrics["per_category"]["rule"]
    assert rule["yaml_valid_rate"] == 0.5   # 1 of 2 YAML-kind items, not 1 of 4
    assert rule["schema_ok_rate"] == 0.5


def test_ttp_no_id_rate_reported(harness):
    scored = [
        {"category": "ttp", "meta": {"leaked": False}, "pass": False,
         "detail": {"kw": 0.0, "ids_found": [], "hallucinated": [], "no_id": True}},
        {"category": "ttp", "meta": {"leaked": False}, "pass": True,
         "detail": {"kw": 1.0, "ids_found": ["T1059"], "hallucinated": [], "no_id": False}},
    ]
    entry = harness.compute_metrics(scored)["per_category"]["ttp"]
    assert entry["no_id_rate"] == 0.5
    assert entry["hallucination_rate"] == 0.0


# --- other scorers --------------------------------------------------------

def test_score_ref_and_kb(harness):
    assert harness.score_kb("powershell command execution", {"keywords": ["powershell"]})[0] is True
    assert harness.score_ref("certutil.exe can be abused", {"title": "certutil.exe", "keywords": ["abused"]})[0] is True
    assert harness.score_ref("unrelated text", {"title": "certutil.exe", "keywords": ["abused"]})[0] is False


def test_score_soc_triage_and_ttp_extract(harness):
    assert harness.score_soc_triage("Severity: high. Verdict: true positive. Isolate the host.", {})[0] is True
    assert harness.score_soc_triage("Interesting alert.", {})[0] is False
    assert harness.score_ttp_extract("T1059 and T1003", {"ids": ["T1059", "T1003"]})[0] is True
    assert harness.score_ttp_extract("T1059 T9999", {"ids": ["T1059"]})[0] is True  # <=1 extra allowed here
    assert harness.score_ttp_extract("T9999", {"ids": ["T1059"]})[0] is False


def test_score_consistency(harness):
    passed, _ = harness.score_consistency(
        ["powershell command execution basics", "powershell command execution explained"],
        {})
    assert isinstance(passed, bool)


# --- load_sets / public fallback (BUG-03) --------------------------------

def test_public_sets_load(harness):
    items = harness.load_sets("all", limit=1, public=True)
    cats = {i["category"] for i in items}
    assert len(items) >= 5
    assert "ttp" in cats and "classification" in cats


def test_default_load_falls_back_or_uses_full(harness):
    items = harness.load_sets("all", limit=1)
    assert len(items) >= 5  # must never silently return 0 on a fresh clone


def test_missing_sets_raise_not_silent_zero(harness, monkeypatch, tmp_path):
    monkeypatch.setattr(harness, "EVAL_SET", tmp_path / "nope.jsonl")
    monkeypatch.setattr(harness, "EVAL_SET_PUBLIC", tmp_path / "nope_public.jsonl")
    monkeypatch.setattr(harness, "PRACTICAL_SET", tmp_path / "nope2.jsonl")
    monkeypatch.setattr(harness, "PRACTICAL_SET_PUBLIC", tmp_path / "nope2_public.jsonl")
    with pytest.raises(FileNotFoundError):
        harness.load_sets("eval")


def test_resolve_files_prefers_full_then_public(harness):
    full = harness.resolve_set_files("eval", public=False)
    assert full and full[0].exists()
    pub = harness.resolve_set_files("eval", public=True)
    assert pub[0].name == "eval_set_public.jsonl"


# --- QA stop truncation (BUG-09) ------------------------------------------

def test_truncate_preserves_multiparagraph_answers(harness):
    text = "First paragraph of the answer.\n\nSecond paragraph continues the answer.\n\nQuestion: leaked?"
    assert harness.truncate_at_stop(text) == (
        "First paragraph of the answer.\n\nSecond paragraph continues the answer.")


def test_truncate_cuts_block_markers(harness):
    assert harness.truncate_at_stop("answer\n\n<|kb|>\nQ: next") == "answer"
    assert harness.truncate_at_stop("answer with no stops") == "answer with no stops"
