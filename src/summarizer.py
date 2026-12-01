"""Dual-backend Medical SOAP Summarizer (Seq2Seq Transformer + Extractive TF-IDF Baseline)."""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import numpy as np

from .config import MAX_INPUT_LENGTH
from .preprocessing import clean_text, compute_input_stats, _sent_tokenize


@dataclass
class GenerationResult:
    summary: str
    model_name: str
    decoding_strategy: str
    latency_s: float
    input_stats: Dict[str, Any]
    summary_word_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExtractiveTFIDFSummarizer:
    """Fast non-neural TF-IDF extractive baseline for clinical dialogues."""

    def __init__(self, max_sentences: int = 8):
        self.model_name = "tfidf-extractive"
        self.max_sentences = max_sentences

    def summarize(
        self,
        dialogue: str,
        decoding_strategy: str = "extractive",
        max_new_tokens: int = 384,
        **_: Any,
    ) -> GenerationResult:
        from sklearn.feature_extraction.text import TfidfVectorizer

        t0 = time.perf_counter()
        cleaned = clean_text(dialogue)
        stats = compute_input_stats(cleaned, tokenizer=None, max_length=MAX_INPUT_LENGTH)
        sents = [s.strip() for s in _sent_tokenize(cleaned) if len(s.split()) >= 5]

        # Scale number of extracted sentences roughly to requested max_new_tokens
        k = max(3, min(self.max_sentences, max_new_tokens // 40))

        if len(sents) <= k:
            summary = " ".join(sents) if sents else cleaned
        else:
            vec = TfidfVectorizer(stop_words="english")
            try:
                X = vec.fit_transform(sents)
                scores = np.asarray(X.sum(axis=1)).ravel()
                top_idx = sorted(np.argsort(scores)[-k:].tolist())
                summary = " ".join(sents[i] for i in top_idx)
            except ValueError:
                summary = " ".join(sents[:k])

        summary = clean_text(summary)
        elapsed = round(time.perf_counter() - t0, 4)
        return GenerationResult(
            summary=summary,
            model_name=self.model_name,
            decoding_strategy="extractive",
            latency_s=elapsed,
            input_stats=stats,
            summary_word_count=len(summary.split()),
        )


class Seq2SeqSummarizer:
    """HuggingFace Seq2Seq summarizer supporting fine-tuned checkpoints & zero-shot BART/BioBART."""

    def __init__(self, model_name_or_path: str, device: Optional[str] = None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.model_name = model_name_or_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

    def _build_generation_config(
        self,
        decoding_strategy: str,
        max_new_tokens: int,
        min_new_tokens: int,
        num_beams: int,
        length_penalty: float,
        top_p: float,
        temperature: float,
        no_repeat_ngram_size: int,
    ):
        from transformers import GenerationConfig

        base_cfg = self.model.generation_config
        gen_kwargs: Dict[str, Any] = {
            "bos_token_id": (
                base_cfg.bos_token_id
                if base_cfg.bos_token_id is not None
                else self.tokenizer.bos_token_id
            ),
            "eos_token_id": (
                base_cfg.eos_token_id
                if base_cfg.eos_token_id is not None
                else self.tokenizer.eos_token_id
            ),
            "pad_token_id": (
                base_cfg.pad_token_id
                if base_cfg.pad_token_id is not None
                else self.tokenizer.pad_token_id
            ),
            "decoder_start_token_id": (
                base_cfg.decoder_start_token_id
                if base_cfg.decoder_start_token_id is not None
                else (self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 2)
            ),
            "forced_bos_token_id": getattr(base_cfg, "forced_bos_token_id", None),
            "max_new_tokens": int(max_new_tokens),
            "min_new_tokens": int(min(min_new_tokens, max(10, max_new_tokens - 10))),
            "no_repeat_ngram_size": int(no_repeat_ngram_size),
        }

        if decoding_strategy == "greedy":
            gen_kwargs.update({"num_beams": 1, "do_sample": False})
        elif decoding_strategy == "top_p":
            gen_kwargs.update(
                {
                    "num_beams": 1,
                    "do_sample": True,
                    "top_p": float(top_p),
                    "temperature": float(temperature),
                }
            )
        else:
            # beam_search or beam_faithful
            gen_kwargs.update(
                {
                    "num_beams": max(2, int(num_beams)),
                    "do_sample": False,
                    "length_penalty": float(length_penalty),
                    "early_stopping": True,
                }
            )

        return GenerationConfig(**gen_kwargs)

    def summarize(
        self,
        dialogue: str,
        decoding_strategy: str = "beam_search",
        max_new_tokens: int = 384,
        min_new_tokens: int = 60,
        num_beams: int = 4,
        length_penalty: float = 1.0,
        top_p: float = 0.9,
        temperature: float = 0.7,
        no_repeat_ngram_size: int = 3,
    ) -> GenerationResult:
        import torch

        t0 = time.perf_counter()
        cleaned = clean_text(dialogue)
        stats = compute_input_stats(cleaned, tokenizer=self.tokenizer, max_length=MAX_INPUT_LENGTH)

        enc = self.tokenizer(
            cleaned,
            max_length=MAX_INPUT_LENGTH,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        gen_cfg = self._build_generation_config(
            decoding_strategy=decoding_strategy,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            num_beams=num_beams,
            length_penalty=length_penalty,
            top_p=top_p,
            temperature=temperature,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )

        with torch.inference_mode():
            gen_ids = self.model.generate(**enc, generation_config=gen_cfg)

        summary = clean_text(self.tokenizer.decode(gen_ids[0], skip_special_tokens=True))
        elapsed = round(time.perf_counter() - t0, 3)
        return GenerationResult(
            summary=summary,
            model_name=self.model_name,
            decoding_strategy=decoding_strategy,
            latency_s=elapsed,
            input_stats=stats,
            summary_word_count=len(summary.split()),
        )


def load_summarizer(model_name_or_path: str, device: Optional[str] = None):
    """Factory that returns either the extractive TF-IDF baseline or a Seq2Seq model."""
    if model_name_or_path == "tfidf-extractive":
        return ExtractiveTFIDFSummarizer()
    return Seq2SeqSummarizer(model_name_or_path=model_name_or_path, device=device)
