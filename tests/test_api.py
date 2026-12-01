"""Integration tests for FastAPI backend endpoints."""

from fastapi.testclient import TestClient

import api
from src.factuality import FactualityReport, SentenceVerdict


class _MockNLIScorer:
    def score_summary(self, source_dialogue: str, summary: str, batch_size: int = 16) -> FactualityReport:
        verdict = SentenceVerdict(
            sentence=summary[:120],
            section="Subjective",
            entail_prob=0.91,
            neutral_prob=0.07,
            contra_prob=0.02,
            faithfulness=0.9785,
            status="supported",
            best_chunk_id=0,
            best_evidence_chunk=source_dialogue[:120],
        )
        return FactualityReport(
            sentences=[verdict],
            entailment_rate=1.0,
            mean_entail_prob=0.91,
            faithfulness_score=0.9785,
            contradiction_rate=0.0,
            supported_count=1,
            unverified_count=0,
            contradicted_count=0,
            total_sentences=1,
            nli_model_name="mock-nli",
            latency_s=0.01,
        )


def test_health_and_samples():
    client = TestClient(api.app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "available_summarizers" in body

    s = client.get("/samples")
    assert s.status_code == 200
    samples = s.json()
    assert len(samples) >= 5
    assert "dialogue" in samples[0]
    assert "reference_soap" in samples[0]


def test_summarize_and_score_endpoints(monkeypatch):
    monkeypatch.setattr(api, "_get_nli_scorer", lambda model_name: _MockNLIScorer())
    client = TestClient(api.app)

    dialogue = (
        "Doctor: What brings you in today?\n"
        "Patient: I have had painless blurry vision in my right eye for one week and intermittent fevers.\n"
        "Doctor: Any past medical history?\n"
        "Patient: No significant past medical history."
    )
    ref_soap = "S: Patient presents with painless blurry vision in the right eye for one week and intermittent fevers."

    resp = client.post(
        "/summarize",
        json={
            "dialogue": dialogue,
            "reference_soap": ref_soap,
            "model_name": "tfidf-extractive",
            "decoding_strategy": "beam_search",
            "include_bertscore": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["generation"]["model_name"] == "tfidf-extractive"
    assert data["factuality"]["faithfulness_score"] > 0.9
    assert data["rouge"]["rougeL"] >= 0.0

    score_resp = client.post(
        "/score-factuality",
        json={"source_dialogue": dialogue, "summary": ref_soap},
    )
    assert score_resp.status_code == 200
    assert score_resp.json()["supported_count"] == 1
