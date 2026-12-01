"""Evaluation metrics: ROUGE-1/2/L, BERTScore P/R/F1, and composite selection score."""

from __future__ import annotations

from typing import Dict, Optional

from rouge_score import rouge_scorer

from .config import DEFAULT_BERTSCORE_MODEL, TARGETS

_ROUGE_SCORER = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True,
)


def compute_rouge(prediction: str, reference: str) -> Dict[str, float]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores for a single summary pair."""
    pred = prediction.strip() if prediction and prediction.strip() else " "
    ref = reference.strip() if reference and reference.strip() else " "
    scores = _ROUGE_SCORER.score(ref, pred)
    return {
        "rouge1": round(float(scores["rouge1"].fmeasure), 4),
        "rouge2": round(float(scores["rouge2"].fmeasure), 4),
        "rougeL": round(float(scores["rougeL"].fmeasure), 4),
    }


def compute_bertscore(
    prediction: str,
    reference: str,
    model_type: str = DEFAULT_BERTSCORE_MODEL,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Compute BERTScore Precision, Recall, and F1 for a single summary pair."""
    import torch
    from bert_score import score as bert_score_fn

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pred = prediction.strip() if prediction and prediction.strip() else "No summary."
    ref = reference.strip() if reference and reference.strip() else "No reference."
    P, R, F1 = bert_score_fn(
        [pred],
        [ref],
        model_type=model_type,
        lang="en",
        device=dev,
        verbose=False,
    )
    return {
        "bertscore_p": round(float(P[0].item()), 4),
        "bertscore_r": round(float(R[0].item()), 4),
        "bertscore_f1": round(float(F1[0].item()), 4),
    }


def compute_composite_score(
    rouge_l: float,
    bertscore_f1: float,
    nli_faithfulness: float,
) -> float:
    """Balanced selection metric: 40% ROUGE-L + 30% BERTScore F1 + 30% NLI Faithfulness."""
    return round(0.40 * rouge_l + 0.30 * bertscore_f1 + 0.30 * nli_faithfulness, 4)


def check_targets(metrics: Dict[str, float]) -> Dict[str, bool]:
    """Check each metric against the project's academic target thresholds."""
    return {k: metrics.get(k, 0.0) >= threshold for k, threshold in TARGETS.items()}
