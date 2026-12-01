"""Unit tests for sliding-window NLI aggregation logic in src.factuality."""

from src.factuality import aggregate_chunk_verdicts


def _dummy_chunks():
    return [
        {"chunk_id": 0, "start_word": 0, "end_word": 280, "text": "Doctor: Any allergies? Patient: No known allergies."},
        {"chunk_id": 1, "start_word": 140, "end_word": 420, "text": "Patient: Blurry vision in my right eye for one week."},
    ]


def test_aggregate_supported_picks_highest_entailment_chunk():
    chunks = _dummy_chunks()
    probs = [
        (0.05, 0.90, 0.05),  # chunk 0 neutral
        (0.92, 0.06, 0.02),  # chunk 1 strongly entails
    ]
    verdict = aggregate_chunk_verdicts(
        sentence="The patient reports blurry vision in the right eye for one week.",
        section="Subjective",
        chunks=chunks,
        chunk_probs=probs,
    )
    assert verdict.status == "supported"
    assert verdict.best_chunk_id == 1
    assert verdict.entail_prob == 0.92
    assert verdict.faithfulness > 0.95


def test_aggregate_contradicted_flags_hallucination():
    chunks = _dummy_chunks()
    probs = [
        (0.02, 0.10, 0.88),  # chunk 0 strongly contradicts
        (0.03, 0.92, 0.05),  # chunk 1 neutral
    ]
    verdict = aggregate_chunk_verdicts(
        sentence="The patient has a severe penicillin allergy.",
        section="Subjective",
        chunks=chunks,
        chunk_probs=probs,
    )
    assert verdict.status == "contradicted"
    assert verdict.best_chunk_id == 0
    assert verdict.contra_prob == 0.88
    assert verdict.faithfulness < 0.05


def test_aggregate_unverified_when_neutral():
    chunks = _dummy_chunks()
    probs = [
        (0.15, 0.75, 0.10),
        (0.20, 0.70, 0.10),
    ]
    verdict = aggregate_chunk_verdicts(
        sentence="Patient will follow up in two weeks.",
        section="Plan",
        chunks=chunks,
        chunk_probs=probs,
    )
    assert verdict.status == "unverified"
