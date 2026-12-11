"""Dual-backend Medical SOAP Summarizer (Seq2Seq Transformer + Extractive TF-IDF Baseline)."""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import numpy as np

from .config import GEN_MAX_NEW_TOKENS, GEN_MIN_NEW_TOKENS, MAX_INPUT_LENGTH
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
        try:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path, dtype=torch.float32)
        except TypeError:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path, torch_dtype=torch.float32)
        self.model = self.model.float()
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
        num_return_sequences: int = 1,
        return_dict_in_generate: bool = False,
        output_scores: bool = False,
    ):
        from transformers import GenerationConfig

        base_cfg = self.model.generation_config
        forced_bos = getattr(base_cfg, "forced_bos_token_id", None)
        if forced_bos is None and getattr(self.model.config, "model_type", "") == "bart":
            forced_bos = 0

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
            "forced_bos_token_id": forced_bos,
            "max_length": None,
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
            # beam_search, beam_faithful, or beam_nli_rerank
            eff_beams = max(2, int(num_beams), int(num_return_sequences))
            gen_kwargs.update(
                {
                    "num_beams": eff_beams,
                    "num_return_sequences": int(num_return_sequences),
                    "do_sample": False,
                    "length_penalty": float(length_penalty),
                    "early_stopping": True,
                }
            )

        if return_dict_in_generate:
            gen_kwargs["return_dict_in_generate"] = True
        if output_scores:
            gen_kwargs["output_scores"] = True

        return GenerationConfig(**gen_kwargs)

    def summarize(
        self,
        dialogue: str,
        decoding_strategy: str = "beam_search",
        max_new_tokens: int = GEN_MAX_NEW_TOKENS,
        min_new_tokens: int = GEN_MIN_NEW_TOKENS,
        num_beams: int = 4,
        length_penalty: float = 1.0,
        top_p: float = 0.9,
        temperature: float = 0.7,
        no_repeat_ngram_size: int = 4,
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

    def summarize_with_nli_rerank(
        self,
        dialogue: str,
        nli_scorer: Any,
        max_new_tokens: int = GEN_MAX_NEW_TOKENS,
        min_new_tokens: int = GEN_MIN_NEW_TOKENS,
        num_beams: int = 6,
        num_candidates: int = 4,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 4,
        nli_weight: float = 0.65,
    ):
        """Closed-loop NLI-Guided Beam Reranking: generate top-K beams and select most faithful."""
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

        k = max(2, min(int(num_candidates), max(2, int(num_beams))))
        gen_cfg = self._build_generation_config(
            decoding_strategy="beam_nli_rerank",
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            num_beams=max(k, int(num_beams)),
            length_penalty=length_penalty,
            top_p=0.9,
            temperature=0.7,
            no_repeat_ngram_size=no_repeat_ngram_size,
            num_return_sequences=k,
            return_dict_in_generate=True,
            output_scores=True,
        )

        with torch.inference_mode():
            out = self.model.generate(**enc, generation_config=gen_cfg)

        candidates = [
            clean_text(d)
            for d in self.tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
        ]
        seq_scores = (
            out.sequences_scores.float().cpu().tolist()
            if getattr(out, "sequences_scores", None) is not None
            else [0.0] * len(candidates)
        )
        gen_elapsed = round(time.perf_counter() - t0, 3)

        reports = [nli_scorer.score_summary(cleaned, cand) for cand in candidates]
        s_min, s_max = min(seq_scores), max(seq_scores)
        best_idx = 0
        best_score = -1e9
        for j, rep in enumerate(reports):
            norm_lp = (seq_scores[j] - s_min) / (s_max - s_min + 1e-8) if s_max > s_min else 1.0
            nli_obj = rep.faithfulness_score - 0.50 * rep.contradiction_rate
            combined = (1.0 - nli_weight) * norm_lp + nli_weight * nli_obj
            if combined > best_score:
                best_score = combined
                best_idx = j

        best_summary = candidates[best_idx]
        gen_res = GenerationResult(
            summary=best_summary,
            model_name=self.model_name,
            decoding_strategy="beam_nli_rerank",
            latency_s=gen_elapsed,
            input_stats=stats,
            summary_word_count=len(best_summary.split()),
        )
        return gen_res, reports[best_idx]


def load_summarizer(model_name_or_path: str, device: Optional[str] = None):
    """Factory that returns either the extractive TF-IDF baseline or a Seq2Seq model."""
    if model_name_or_path == "tfidf-extractive":
        return ExtractiveTFIDFSummarizer()
    return Seq2SeqSummarizer(model_name_or_path=model_name_or_path, device=device)
