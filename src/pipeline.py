"""Unified end-to-end Medical SOAP Summarization & Factuality Scoring pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from .config import (
    DEFAULT_BERTSCORE_MODEL,
    DEFAULT_NLI_MODEL,
    GEN_MAX_NEW_TOKENS,
    GEN_MIN_NEW_TOKENS,
)
from .factuality import FactualityReport, NLIFactualityScorer
from .metrics import compute_bertscore, compute_rouge
from .preprocessing import parse_dialogue_turns, parse_soap_sections
from .summarizer import GenerationResult, load_summarizer


@dataclass
class PipelineOutput:
    generation: GenerationResult
    factuality: FactualityReport
    soap_sections: Dict[str, str]
    dialogue_turns: list
    rouge: Optional[Dict[str, float]] = None
    bertscore: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "generation": self.generation.to_dict(),
            "factuality": self.factuality.to_dict(),
            "soap_sections": self.soap_sections,
            "dialogue_turns": self.dialogue_turns,
            "rouge": self.rouge,
            "bertscore": self.bertscore,
        }


class MedicalSOAPPipeline:
    """Coordinates preprocessing, SOAP summarization, NLI factuality, and reference metrics."""

    def __init__(
        self,
        summarizer_model: str,
        nli_model: str = DEFAULT_NLI_MODEL,
        device: Optional[str] = None,
    ):
        self.summarizer = load_summarizer(summarizer_model, device=device)
        self.nli_scorer = NLIFactualityScorer(model_name=nli_model, device=device)
        self.device = device

    def run(
        self,
        dialogue: str,
        reference_soap: Optional[str] = None,
        decoding_strategy: str = "beam_search",
        max_new_tokens: int = GEN_MAX_NEW_TOKENS,
        min_new_tokens: int = GEN_MIN_NEW_TOKENS,
        num_beams: int = 4,
        length_penalty: float = 1.0,
        top_p: float = 0.9,
        temperature: float = 0.7,
        no_repeat_ngram_size: int = 4,
        include_bertscore: bool = False,
        bertscore_model: str = DEFAULT_BERTSCORE_MODEL,
    ) -> PipelineOutput:
        if decoding_strategy == "beam_nli_rerank" and hasattr(
            self.summarizer, "summarize_with_nli_rerank"
        ):
            gen_result, factuality_report = self.summarizer.summarize_with_nli_rerank(
                dialogue=dialogue,
                nli_scorer=self.nli_scorer,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                num_beams=max(6, num_beams),
                num_candidates=4,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
        else:
            gen_result = self.summarizer.summarize(
                dialogue=dialogue,
                decoding_strategy=decoding_strategy,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                num_beams=num_beams,
                length_penalty=length_penalty,
                top_p=top_p,
                temperature=temperature,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )

            factuality_report = self.nli_scorer.score_summary(
                source_dialogue=dialogue,
                summary=gen_result.summary,
            )

        rouge_scores = None
        bert_scores = None
        if reference_soap and reference_soap.strip():
            rouge_scores = compute_rouge(gen_result.summary, reference_soap)
            if include_bertscore:
                bert_scores = compute_bertscore(
                    gen_result.summary,
                    reference_soap,
                    model_type=bertscore_model,
                    device=self.device,
                )

        return PipelineOutput(
            generation=gen_result,
            factuality=factuality_report,
            soap_sections=parse_soap_sections(gen_result.summary),
            dialogue_turns=parse_dialogue_turns(dialogue),
            rouge=rouge_scores,
            bertscore=bert_scores,
        )
