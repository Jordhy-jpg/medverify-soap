"""Sliding-window Natural Language Inference (NLI) Factuality Scorer.

Implements a SummaC-style sentence-level entailment evaluator using RoBERTa-large-MNLI
(or DeBERTa-v3-small-NLI for lightweight CPU deployments) over overlapping source dialogue
windows so long clinical transcripts are never truncated past the 512-token NLI limit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import DEFAULT_NLI_MODEL
from .preprocessing import build_evidence_windows, split_summary_sentences


@dataclass
class SentenceVerdict:
    sentence: str
    section: str
    entail_prob: float
    neutral_prob: float
    contra_prob: float
    faithfulness: float
    status: str  # "supported" | "unverified" | "contradicted"
    best_chunk_id: int
    best_evidence_chunk: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FactualityReport:
    sentences: List[SentenceVerdict]
    entailment_rate: float
    mean_entail_prob: float
    faithfulness_score: float
    contradiction_rate: float
    supported_count: int
    unverified_count: int
    contradicted_count: int
    total_sentences: int
    nli_model_name: str
    latency_s: float

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["sentences"] = [s.to_dict() for s in self.sentences]
        return d


def aggregate_chunk_verdicts(
    sentence: str,
    section: str,
    chunks: List[Dict[str, object]],
    chunk_probs: List[Tuple[float, float, float]],
    entail_threshold: float = 0.50,
    contra_threshold: float = 0.40,
) -> SentenceVerdict:
    """Aggregate (entail, neutral, contra) probabilities across source evidence windows.

    - ``pe`` = max entailment probability across all windows (evidence may appear anywhere).
    - If entailed (``pe >= entail_threshold``), ``pc`` is taken from the supporting window
      so unrelated dialogue turns cannot falsely penalize a verified fact.
    - Otherwise, ``pc`` is taken from the highest-contradiction window.
    - ``faithfulness`` = pe / (pe + pc + 1e-8) (normalized factual confidence).
    """
    best_entail_idx = int(np.argmax([p[0] for p in chunk_probs]))
    pe = float(chunk_probs[best_entail_idx][0])
    pn = float(chunk_probs[best_entail_idx][1])

    best_contra_idx = int(np.argmax([p[2] for p in chunk_probs]))
    is_entailed = pe >= entail_threshold

    if is_entailed:
        pc = float(chunk_probs[best_entail_idx][2])
        status = "supported"
        evidence_idx = best_entail_idx
    else:
        pc = float(chunk_probs[best_contra_idx][2])
        is_contradicted = pc >= contra_threshold
        status = "contradicted" if is_contradicted else "unverified"
        evidence_idx = best_contra_idx if is_contradicted else best_entail_idx

    faith = pe / (pe + pc + 1e-8)
    evidence_chunk = chunks[evidence_idx]
    return SentenceVerdict(
        sentence=sentence,
        section=section,
        entail_prob=round(pe, 4),
        neutral_prob=round(pn, 4),
        contra_prob=round(pc, 4),
        faithfulness=round(faith, 4),
        status=status,
        best_chunk_id=int(evidence_chunk["chunk_id"]),
        best_evidence_chunk=str(evidence_chunk["text"]),
    )


class NLIFactualityScorer:
    """Sentence-level NLI factuality verifier with SummaC-style turn/sentence windowing."""

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        device: Optional[str] = None,
        max_window_words: int = 160,
        entail_threshold: float = 0.50,
        contra_threshold: float = 0.40,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_window_words = max_window_words
        self.entail_threshold = entail_threshold
        self.contra_threshold = contra_threshold

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        id2label = {int(k): v.upper() for k, v in self.model.config.id2label.items()}
        self.entail_idx: Optional[int] = None
        self.neutral_idx: Optional[int] = None
        self.contra_idx: Optional[int] = None
        for idx, lbl in id2label.items():
            if "ENTAIL" in lbl:
                self.entail_idx = idx
            elif "CONTRADICT" in lbl:
                self.contra_idx = idx
            elif "NEUTRAL" in lbl:
                self.neutral_idx = idx
        if self.entail_idx is None or self.contra_idx is None:
            raise ValueError(f"Could not map NLI labels for {model_name}: {id2label}")

    def score_summary(
        self,
        source_dialogue: str,
        summary: str,
        batch_size: int = 16,
    ) -> FactualityReport:
        """Score every sentence of ``summary`` against granular windows of ``source_dialogue``."""
        import torch

        t0 = time.perf_counter()
        chunks = build_evidence_windows(
            source_dialogue,
            max_window_words=self.max_window_words,
        )
        sent_records = split_summary_sentences(summary)

        if not chunks or not sent_records:
            return FactualityReport(
                sentences=[],
                entailment_rate=0.0,
                mean_entail_prob=0.0,
                faithfulness_score=0.0,
                contradiction_rate=0.0,
                supported_count=0,
                unverified_count=0,
                contradicted_count=0,
                total_sentences=0,
                nli_model_name=self.model_name,
                latency_s=round(time.perf_counter() - t0, 3),
            )

        premises: List[str] = []
        hypotheses: List[str] = []
        pair_sent_idx: List[int] = []

        for s_idx, rec in enumerate(sent_records):
            for ch in chunks:
                premises.append(str(ch["text"]))
                hypotheses.append(rec["sentence"])
                pair_sent_idx.append(s_idx)

        per_sent_probs: List[List[Tuple[float, float, float]]] = [[] for _ in sent_records]

        with torch.inference_mode():
            for i in range(0, len(premises), batch_size):
                enc = self.tokenizer(
                    premises[i : i + batch_size],
                    hypotheses[i : i + batch_size],
                    truncation="only_first",
                    max_length=512,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                for offset, row in enumerate(probs):
                    s_idx = pair_sent_idx[i + offset]
                    pe = float(row[self.entail_idx])
                    pc = float(row[self.contra_idx])
                    pn = (
                        float(row[self.neutral_idx])
                        if self.neutral_idx is not None
                        else max(0.0, 1.0 - pe - pc)
                    )
                    per_sent_probs[s_idx].append((pe, pn, pc))

        verdicts: List[SentenceVerdict] = []
        for s_idx, rec in enumerate(sent_records):
            verdicts.append(
                aggregate_chunk_verdicts(
                    sentence=rec["sentence"],
                    section=rec["section"],
                    chunks=chunks,
                    chunk_probs=per_sent_probs[s_idx],
                    entail_threshold=self.entail_threshold,
                    contra_threshold=self.contra_threshold,
                )
            )

        supported_count = sum(1 for v in verdicts if v.status == "supported")
        unverified_count = sum(1 for v in verdicts if v.status == "unverified")
        contradicted_count = sum(1 for v in verdicts if v.status == "contradicted")
        total = len(verdicts)

        return FactualityReport(
            sentences=verdicts,
            entailment_rate=round(supported_count / total, 4),
            mean_entail_prob=round(float(np.mean([v.entail_prob for v in verdicts])), 4),
            faithfulness_score=round(float(np.mean([v.faithfulness for v in verdicts])), 4),
            contradiction_rate=round(contradicted_count / total, 4),
            supported_count=supported_count,
            unverified_count=unverified_count,
            contradicted_count=contradicted_count,
            total_sentences=total,
            nli_model_name=self.model_name,
            latency_s=round(time.perf_counter() - t0, 3),
        )
