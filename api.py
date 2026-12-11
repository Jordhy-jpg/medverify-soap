"""FastAPI REST Backend for Medical SOAP Summarization & NLI Factuality Verification."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import (
    DEFAULT_NLI_MODEL,
    EXPERIMENTS_CSV_PATH,
    GEN_MAX_NEW_TOKENS,
    GEN_MIN_NEW_TOKENS,
    SAMPLE_DIALOGUES_PATH,
    get_available_nli_models,
    get_available_summarizer_models,
    has_finetuned_checkpoint,
)
from src.factuality import NLIFactualityScorer
from src.metrics import compute_bertscore, compute_rouge
from src.preprocessing import parse_dialogue_turns, parse_soap_sections
from src.summarizer import load_summarizer

app = FastAPI(
    title="MedVerify SOAP API",
    description="Domain-Specific Clinical SOAP Note Summarization with Sliding-Window NLI Factuality Scoring.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=2)
def _get_summarizer(model_name_or_path: str):
    return load_summarizer(model_name_or_path)


@lru_cache(maxsize=2)
def _get_nli_scorer(model_name: str):
    return NLIFactualityScorer(model_name=model_name)


class SummarizeRequest(BaseModel):
    dialogue: str = Field(..., min_length=10, description="Raw doctor-patient consultation transcript")
    reference_soap: Optional[str] = Field(None, description="Optional reference SOAP note for ROUGE/BERTScore")
    model_name: Optional[str] = Field(
        None,
        description="Model identifier or local checkpoint path. Defaults to fine-tuned checkpoint if synced, else BioBART-base.",
    )
    nli_model_name: str = Field(DEFAULT_NLI_MODEL, description="HuggingFace NLI model identifier")
    decoding_strategy: str = Field(
        "beam_search", pattern="^(beam_search|beam_faithful|beam_nli_rerank|greedy|top_p)$"
    )
    max_new_tokens: int = Field(GEN_MAX_NEW_TOKENS, ge=64, le=600)
    min_new_tokens: int = Field(GEN_MIN_NEW_TOKENS, ge=16, le=256)
    num_beams: int = Field(4, ge=1, le=8)
    length_penalty: float = Field(1.0, ge=0.5, le=2.0)
    top_p: float = Field(0.9, ge=0.1, le=1.0)
    temperature: float = Field(0.7, ge=0.1, le=2.0)
    no_repeat_ngram_size: int = Field(4, ge=0, le=6)
    include_bertscore: bool = Field(False, description="Compute BERTScore when reference_soap is provided")


class ScoreFactualityRequest(BaseModel):
    source_dialogue: str = Field(..., min_length=10)
    summary: str = Field(..., min_length=5)
    nli_model_name: str = Field(DEFAULT_NLI_MODEL)


@app.get("/health")
def health() -> Dict[str, Any]:
    import torch

    return {
        "status": "ok",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "finetuned_checkpoint_available": has_finetuned_checkpoint(),
        "available_summarizers": get_available_summarizer_models(),
        "available_nli_models": get_available_nli_models(),
    }


@app.get("/samples")
def list_samples() -> List[Dict[str, Any]]:
    if not SAMPLE_DIALOGUES_PATH.exists():
        return []
    return json.loads(SAMPLE_DIALOGUES_PATH.read_text(encoding="utf-8"))


@app.get("/benchmarks")
def get_benchmarks() -> Dict[str, Any]:
    if not EXPERIMENTS_CSV_PATH.exists():
        return {
            "synced": False,
            "message": "Colab benchmarks not found locally. Download the artifacts from Google Drive (https://drive.google.com/drive/folders/1Zg4i-N917264E7sDTJffAn91rBGSo0nE) into `artifacts_from_colab/`.",
            "experiments": [],
        }
    df = pd.read_csv(EXPERIMENTS_CSV_PATH)
    return {
        "synced": True,
        "experiments": df.where(pd.notnull(df), None).to_dict(orient="records"),
    }


@app.post("/summarize")
def summarize(req: SummarizeRequest) -> Dict[str, Any]:
    available = get_available_summarizer_models()
    model_id = req.model_name or next(iter(available.values()))
    try:
        summarizer = _get_summarizer(model_id)
        nli = _get_nli_scorer(req.nli_model_name)
        if req.decoding_strategy == "beam_nli_rerank" and hasattr(
            summarizer, "summarize_with_nli_rerank"
        ):
            gen, factuality = summarizer.summarize_with_nli_rerank(
                dialogue=req.dialogue,
                nli_scorer=nli,
                max_new_tokens=req.max_new_tokens,
                min_new_tokens=req.min_new_tokens,
                num_beams=max(6, req.num_beams),
                num_candidates=4,
                length_penalty=req.length_penalty,
                no_repeat_ngram_size=req.no_repeat_ngram_size,
            )
        else:
            gen = summarizer.summarize(
                dialogue=req.dialogue,
                decoding_strategy=req.decoding_strategy,
                max_new_tokens=req.max_new_tokens,
                min_new_tokens=req.min_new_tokens,
                num_beams=req.num_beams,
                length_penalty=req.length_penalty,
                top_p=req.top_p,
                temperature=req.temperature,
                no_repeat_ngram_size=req.no_repeat_ngram_size,
            )
            factuality = nli.score_summary(req.dialogue, gen.summary)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    rouge_scores = None
    bert_scores = None
    if req.reference_soap and req.reference_soap.strip():
        rouge_scores = compute_rouge(gen.summary, req.reference_soap)
        if req.include_bertscore:
            bert_scores = compute_bertscore(gen.summary, req.reference_soap)

    return {
        "generation": gen.to_dict(),
        "soap_sections": parse_soap_sections(gen.summary),
        "dialogue_turns": parse_dialogue_turns(req.dialogue),
        "factuality": factuality.to_dict(),
        "rouge": rouge_scores,
        "bertscore": bert_scores,
    }


@app.post("/score-factuality")
def score_factuality(req: ScoreFactualityRequest) -> Dict[str, Any]:
    try:
        nli = _get_nli_scorer(req.nli_model_name)
        report = nli.score_summary(req.source_dialogue, req.summary)
        return report.to_dict()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
