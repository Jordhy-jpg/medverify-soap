"""Unit tests for ROUGE, composite scoring, and target threshold checks."""

from src.metrics import check_targets, compute_composite_score, compute_rouge


def test_compute_rouge_identical_texts():
    text = "S: Patient has painless blurry vision in the right eye for one week."
    scores = compute_rouge(text, text)
    assert scores["rouge1"] == 1.0
    assert scores["rouge2"] == 1.0
    assert scores["rougeL"] == 1.0


def test_compute_rouge_disjoint_texts():
    scores = compute_rouge("apple banana orange", "zebra giraffe elephant")
    assert scores["rouge1"] == 0.0
    assert scores["rougeL"] == 0.0


def test_compute_composite_score_weights():
    score = compute_composite_score(rouge_l=0.50, bertscore_f1=0.90, nli_faithfulness=0.90)
    # 0.40 * 0.50 + 0.30 * 0.90 + 0.30 * 0.90 = 0.20 + 0.27 + 0.27 = 0.74
    assert score == 0.74


def test_check_targets():
    passing = {
        "rougeL": 0.45,
        "bertscore_f1": 0.91,
        "nli_faithfulness": 0.88,
        "nli_entailment_rate": 0.75,
    }
    assert all(check_targets(passing).values())

    failing = {
        "rougeL": 0.30,
        "bertscore_f1": 0.91,
        "nli_faithfulness": 0.88,
        "nli_entailment_rate": 0.75,
    }
    res = check_targets(failing)
    assert res["rougeL"] is False
    assert res["nli_faithfulness"] is True
