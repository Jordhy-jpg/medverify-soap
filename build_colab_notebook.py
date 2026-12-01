"""Builds the self-contained overnight Colab training & evaluation notebook
for Medical SOAP Note Summarization with NLI Factuality Scoring.
"""

import ast
import json
import secrets
from pathlib import Path

NOTEBOOK_PATH = Path("/home/antigravity/deep-learning-summariser/Deep_Learning_Summariser.ipynb")


def make_md_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {"id": secrets.token_urlsafe(9)[:12]},
        "source": lines,
    }


def make_code_cell(code: str) -> dict:
    lines = [line + "\n" for line in code.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"id": secrets.token_urlsafe(9)[:12]},
        "outputs": [],
        "source": lines,
    }


CELLS = [
    make_md_cell(
        """# Deep Learning Summariser — Medical SOAP Notes + NLI Factuality Scoring

**Automated Overnight Training, Benchmarking & Evaluation Pipeline**

- **Dataset:** `omi-health/medical-dialogue-to-soap-summary` (9,250 train / 500 val / 250 test doctor–patient dialogues → structured SOAP notes)
- **Models Evaluated:**
  - *Baselines:* Extractive TF-IDF, Zero-shot `facebook/bart-base`, Zero-shot `facebook/bart-large-cnn`
  - *Fine-Tuned Candidates:* `facebook/bart-base`, `GanjinZero/biobart-base`, and (if needed to cross target thresholds) `facebook/bart-large` & `GanjinZero/biobart-large`
- **Factuality Engine:** Sliding-window `FacebookAI/roberta-large-mnli` (SummaC-style sentence-level entailment & contradiction scoring, avoiding 512-token truncation)
- **Metrics:** ROUGE-1, ROUGE-2, ROUGE-L, BERTScore (P/R/F1), NLI Direct Entailment %, NLI Faithfulness %, NLI Contradiction %
- **Checkpointing & Resumability:** All results, plots, predictions, and best model weights are saved continuously to `/content/drive/MyDrive/DeepLearningSummariser/`. If a session disconnects, simply click **Run All** again to resume from the last completed experiment.

> **Before going to sleep:** Click **Runtime → Run all**, approve the Google Drive mount prompt in Cell 2, and let it run unattended!"""
    ),
    make_code_cell(
        """# Cell 1: Verify GPU Hardware & Mount Google Drive (approve popup if prompted)
import os
import subprocess
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
    print("BF16 supported:", torch.cuda.is_bf16_supported())
else:
    print("WARNING: No GPU detected! Switch Runtime -> Change runtime type -> L4/T4 GPU.")

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

DRIVE_DIR = "/content/drive/MyDrive/DeepLearningSummariser"
LOCAL_WORK_DIR = "/content/work_summariser"
os.makedirs(DRIVE_DIR, exist_ok=True)
os.makedirs(os.path.join(DRIVE_DIR, "plots"), exist_ok=True)
os.makedirs(LOCAL_WORK_DIR, exist_ok=True)
print("Drive output directory ready:", DRIVE_DIR)"""
    ),
    make_code_cell(
        """# Cell 2: Install Required Packages
import subprocess, sys

packages = [
    "transformers>=4.44.0",
    "datasets>=2.20.0",
    "accelerate>=0.33.0",
    "evaluate>=0.4.2",
    "rouge-score>=0.1.2",
    "bert-score>=0.3.13",
    "scikit-learn>=1.4.0",
    "nltk>=3.8.1",
    "matplotlib>=3.8.0",
    "seaborn>=0.13.0",
    "pandas>=2.1.0",
    "sentencepiece",
    "protobuf",
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade"] + packages)

import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

import transformers, datasets, evaluate
print(f"transformers={transformers.__version__}, datasets={datasets.__version__}, evaluate={evaluate.__version__}")"""
    ),
    make_code_cell(
        """# Cell 3: Global Configuration, Thresholds & Experiment Ladder
import gc
import inspect
import json
import math
import os
import re
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
USE_FP16 = torch.cuda.is_available() and not USE_BF16
AMP_DTYPE = torch.bfloat16 if USE_BF16 else (torch.float16 if USE_FP16 else torch.float32)

# Dataset & Sequence Limits
DATASET_NAME = "omi-health/medical-dialogue-to-soap-summary"
MAX_INPUT_LENGTH = 1024
MAX_TARGET_LENGTH = 448
GEN_MAX_NEW_TOKENS = 400
VAL_EVAL_LIMIT = 200   # Validation subset for fast apples-to-apples tuning comparison
TEST_EVAL_LIMIT = None # None = full 250-example test split for final decoding benchmarks

# NLI Factuality & BERTScore Models
NLI_MODEL_NAME = "FacebookAI/roberta-large-mnli"
BERTSCORE_MODEL = "roberta-large"

# Reasonable Academic Target Thresholds for Medical SOAP Note Summarization
# (Core runs 1-3 always execute so LR, epoch, and backbone comparisons are guaranteed for the report.
#  After core runs, the loop stops escalating once ALL thresholds are met.)
TARGETS = {
    "rougeL": 0.42,                  # Strong abstractive ROUGE-L on multi-section SOAP notes
    "bertscore_f1": 0.89,            # High clinical semantic fidelity
    "nli_faithfulness": 0.85,        # P(entail) / (P(entail) + P(contra)) >= 85%
    "nli_entailment_rate": 0.70,     # >= 70% of summary sentences directly entailed (P >= 0.5)
}

# Ordered Fine-Tuning Experiment Ladder
# 'required_for_report=True' runs always execute to populate your course LR/epoch/model ablation tables.
EXPERIMENT_LADDER = [
    {
        "run_id": "ft_bart_base_lr3e5_ep3",
        "label": "BART-base (lr=3e-5, 3 ep)",
        "model_name": "facebook/bart-base",
        "lr": 3e-5,
        "epochs": 3,
        "batch_size": 8,
        "grad_accum": 2,
        "label_smoothing": 0.0,
        "warmup_ratio": 0.06,
        "weight_decay": 0.01,
        "grad_ckpt": False,
        "required_for_report": True,
    },
    {
        "run_id": "ft_bart_base_lr5e5_ep5",
        "label": "BART-base (lr=5e-5, 5 ep)",
        "model_name": "facebook/bart-base",
        "lr": 5e-5,
        "epochs": 5,
        "batch_size": 8,
        "grad_accum": 2,
        "label_smoothing": 0.05,
        "warmup_ratio": 0.06,
        "weight_decay": 0.01,
        "grad_ckpt": False,
        "required_for_report": True,
    },
    {
        "run_id": "ft_biobart_base_lr3e5_ep4",
        "label": "BioBART-base (lr=3e-5, 4 ep)",
        "model_name": "GanjinZero/biobart-base",
        "lr": 3e-5,
        "epochs": 4,
        "batch_size": 8,
        "grad_accum": 2,
        "label_smoothing": 0.05,
        "warmup_ratio": 0.08,
        "weight_decay": 0.01,
        "grad_ckpt": False,
        "required_for_report": True,
    },
    {
        "run_id": "ft_biobart_base_lr5e5_ep6",
        "label": "BioBART-base (lr=5e-5, 6 ep, ls=0.1)",
        "model_name": "GanjinZero/biobart-base",
        "lr": 5e-5,
        "epochs": 6,
        "batch_size": 8,
        "grad_accum": 2,
        "label_smoothing": 0.1,
        "warmup_ratio": 0.08,
        "weight_decay": 0.02,
        "grad_ckpt": False,
        "required_for_report": False,
    },
    {
        "run_id": "ft_bart_large_lr2e5_ep5",
        "label": "BART-large (lr=2e-5, 5 ep, ls=0.1)",
        "model_name": "facebook/bart-large",
        "lr": 2e-5,
        "epochs": 5,
        "batch_size": 4,
        "grad_accum": 4,
        "label_smoothing": 0.1,
        "warmup_ratio": 0.08,
        "weight_decay": 0.01,
        "grad_ckpt": True,
        "required_for_report": False,
    },
    {
        "run_id": "ft_biobart_large_lr2e5_ep6",
        "label": "BioBART-large (lr=2e-5, 6 ep, ls=0.1)",
        "model_name": "GanjinZero/biobart-large",
        "lr": 2e-5,
        "epochs": 6,
        "batch_size": 4,
        "grad_accum": 4,
        "label_smoothing": 0.1,
        "warmup_ratio": 0.08,
        "weight_decay": 0.02,
        "grad_ckpt": True,
        "required_for_report": False,
    },
]

# Paths in Drive
RESULTS_JSON = os.path.join(DRIVE_DIR, "experiments_summary.json")
RESULTS_CSV = os.path.join(DRIVE_DIR, "experiments_summary.csv")
BEST_MODEL_DIR = os.path.join(DRIVE_DIR, "best_model")
BEST_META_JSON = os.path.join(DRIVE_DIR, "best_model_meta.json")
TEST_PREDS_JSON = os.path.join(DRIVE_DIR, "test_predictions_best.json")
DECODING_CSV = os.path.join(DRIVE_DIR, "decoding_comparison.csv")

def load_results():
    if os.path.exists(RESULTS_JSON):
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_results(results):
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    if results:
        pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)

def get_completed_ids(results):
    return {r["run_id"] for r in results}

def meets_targets(metrics: dict) -> bool:
    return all(metrics.get(k, 0.0) >= v for k, v in TARGETS.items())

def composite_score(metrics: dict) -> float:
    # Balanced selection score: 40% ROUGE-L + 30% BERTScore F1 + 30% NLI Faithfulness
    return (
        0.40 * metrics.get("rougeL", 0.0)
        + 0.30 * metrics.get("bertscore_f1", 0.0)
        + 0.30 * metrics.get("nli_faithfulness", 0.0)
    )

def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(f"Device: {DEVICE} | AMP dtype: {AMP_DTYPE}")
print("Target thresholds:", json.dumps(TARGETS, indent=2))
print("Previously completed runs found on Drive:", sorted(get_completed_ids(load_results())))"""
    ),
    make_code_cell(
        """# Cell 4: Load & Inspect Medical SOAP Dataset
from datasets import load_dataset

raw_ds = load_dataset(DATASET_NAME)
print(raw_ds)

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\\r\\n", "\\n").replace("\\r", "\\n")
    text = re.sub(r"[ \\t]+", " ", text)
    text = re.sub(r"\\n{3,}", "\\n\\n", text)
    return text.strip()

def preprocess_split(split):
    return split.map(
        lambda x: {
            "dialogue": clean_text(x["dialogue"]),
            "soap": clean_text(x["soap"]),
        },
        desc="Cleaning text",
    )

dataset = {
    "train": preprocess_split(raw_ds["train"]),
    "validation": preprocess_split(raw_ds["validation"]),
    "test": preprocess_split(raw_ds["test"]),
}

# Dataset statistics for the written report
stats = {}
for split_name, ds_split in dataset.items():
    d_lens = [len(x.split()) for x in ds_split["dialogue"]]
    s_lens = [len(x.split()) for x in ds_split["soap"]]
    stats[split_name] = {
        "count": len(ds_split),
        "dialogue_words_mean": round(float(np.mean(d_lens)), 1),
        "dialogue_words_p95": round(float(np.percentile(d_lens, 95)), 1),
        "soap_words_mean": round(float(np.mean(s_lens)), 1),
        "soap_words_p95": round(float(np.percentile(s_lens, 95)), 1),
    }

with open(os.path.join(DRIVE_DIR, "dataset_stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2)

print("Dataset Statistics:")
print(json.dumps(stats, indent=2))

val_eval_ds = dataset["validation"].select(range(min(VAL_EVAL_LIMIT, len(dataset["validation"]))))
test_eval_ds = (
    dataset["test"].select(range(min(TEST_EVAL_LIMIT, len(dataset["test"]))))
    if TEST_EVAL_LIMIT
    else dataset["test"]
)
print(f"Validation eval subset: {len(val_eval_ds)} | Test eval split: {len(test_eval_ds)}")"""
    ),
    make_code_cell(
        """# Cell 5: Evaluation Engine — ROUGE, BERTScore & Sliding-Window NLI Factuality Scorer
import nltk
import evaluate
from bert_score import score as bert_score_fn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

rouge_metric = evaluate.load("rouge")


class NLIFactualityScorer:
    \"\"\"SummaC-style sliding-window NLI factuality evaluator using RoBERTa-large-MNLI.

    Splits source dialogues into overlapping windows so long doctor-patient transcripts
    are never truncated past RoBERTa's 512-token limit. Scores each summary sentence
    against all source chunks and aggregates entailment & contradiction probabilities.
    \"\"\"

    def __init__(self, model_name: str = NLI_MODEL_NAME, device: str = DEVICE):
        self.model_name = model_name
        self.device = device
        self.tokenizer = None
        self.model = None
        self.entail_idx = None
        self.contra_idx = None

    def load(self):
        if self.model is not None:
            return
        print(f"Loading NLI scorer: {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        id2label = {int(k): v.upper() for k, v in self.model.config.id2label.items()}
        for idx, lbl in id2label.items():
            if "ENTAIL" in lbl:
                self.entail_idx = idx
            elif "CONTRADICT" in lbl:
                self.contra_idx = idx
        assert self.entail_idx is not None and self.contra_idx is not None, f"Unexpected labels: {id2label}"
        print(f"NLI labels mapped: entail={self.entail_idx}, contra={self.contra_idx} ({id2label})")

    def unload(self):
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        free_gpu()

    @staticmethod
    def chunk_source(text: str, window_words: int = 280, stride_words: int = 140):
        words = text.split()
        if len(words) <= window_words:
            return [text]
        chunks = []
        start = 0
        while start < len(words):
            end = min(start + window_words, len(words))
            chunks.append(" ".join(words[start:end]))
            if end == len(words):
                break
            start += stride_words
        return chunks

    @staticmethod
    def split_summary_sentences(summary: str):
        sentences = []
        for line in summary.split("\\n"):
            line = line.strip()
            if not line:
                continue
            # Strip leading SOAP section labels like "S:", "O:", "A:", "P:", "Subjective:"
            cleaned = re.sub(r"^(?:[SOAP]|Subjective|Objective|Assessment|Plan)\\s*:\\s*", "", line, flags=re.I).strip()
            if not cleaned:
                continue
            for sent in nltk.sent_tokenize(cleaned):
                sent = sent.strip()
                if len(sent.split()) >= 4:
                    sentences.append(sent)
        if not sentences and summary.strip():
            sentences = [summary.strip()]
        return sentences

    @torch.inference_mode()
    def score_batch(self, sources, summaries, batch_size: int = 64, return_details: bool = False):
        self.load()
        pairs_premise = []
        pairs_hyp = []
        # Map each pair back to (doc_idx, sent_idx)
        pair_meta = []
        doc_sentences = []

        for doc_idx, (src, summ) in enumerate(zip(sources, summaries)):
            chunks = self.chunk_source(src)
            sents = self.split_summary_sentences(summ)
            doc_sentences.append(sents)
            for sent_idx, sent in enumerate(sents):
                for ch in chunks:
                    pairs_premise.append(ch)
                    pairs_hyp.append(sent)
                    pair_meta.append((doc_idx, sent_idx))

        all_entail = np.zeros(len(pairs_premise), dtype=np.float32)
        all_contra = np.zeros(len(pairs_premise), dtype=np.float32)

        for i in range(0, len(pairs_premise), batch_size):
            enc = self.tokenizer(
                pairs_premise[i : i + batch_size],
                pairs_hyp[i : i + batch_size],
                truncation="only_first",
                max_length=512,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=(self.device == "cuda")):
                logits = self.model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            all_entail[i : i + batch_size] = probs[:, self.entail_idx]
            all_contra[i : i + batch_size] = probs[:, self.contra_idx]

        # Aggregate chunk scores per (doc_idx, sent_idx)
        sent_scores = {}
        for idx, (doc_idx, sent_idx) in enumerate(pair_meta):
            e = float(all_entail[idx])
            c = float(all_contra[idx])
            key = (doc_idx, sent_idx)
            if key not in sent_scores:
                sent_scores[key] = {"max_entail": e, "best_rel": e + c, "rel_contra": c, "max_contra": c}
            else:
                entry = sent_scores[key]
                if e > entry["max_entail"]:
                    entry["max_entail"] = e
                if c > entry["max_contra"]:
                    entry["max_contra"] = c
                if (e + c) > entry["best_rel"]:
                    entry["best_rel"] = e + c
                    entry["rel_contra"] = c

        doc_entail_rates = []
        doc_mean_entail = []
        doc_faithfulness = []
        doc_contra_rates = []
        detailed_docs = []

        for doc_idx, sents in enumerate(doc_sentences):
            if not sents:
                doc_entail_rates.append(0.0)
                doc_mean_entail.append(0.0)
                doc_faithfulness.append(0.0)
                doc_contra_rates.append(1.0)
                detailed_docs.append([])
                continue

            s_entailed = []
            s_eprobs = []
            s_faith = []
            s_contra = []
            sent_records = []

            for sent_idx, sent in enumerate(sents):
                sc = sent_scores[(doc_idx, sent_idx)]
                pe = sc["max_entail"]
                pc = sc["rel_contra"]
                faith = pe / (pe + pc + 1e-8)
                is_entailed = pe >= 0.50
                is_contradicted = (not is_entailed) and (pc >= 0.40)

                s_entailed.append(1.0 if is_entailed else 0.0)
                s_eprobs.append(pe)
                s_faith.append(faith)
                s_contra.append(1.0 if is_contradicted else 0.0)

                if return_details:
                    status = "supported" if is_entailed else ("contradicted" if is_contradicted else "unverified")
                    sent_records.append({
                        "sentence": sent,
                        "entail_prob": round(pe, 4),
                        "contra_prob": round(pc, 4),
                        "faithfulness": round(faith, 4),
                        "status": status,
                    })

            doc_entail_rates.append(float(np.mean(s_entailed)))
            doc_mean_entail.append(float(np.mean(s_eprobs)))
            doc_faithfulness.append(float(np.mean(s_faith)))
            doc_contra_rates.append(float(np.mean(s_contra)))
            if return_details:
                detailed_docs.append(sent_records)

        summary_metrics = {
            "nli_entailment_rate": round(float(np.mean(doc_entail_rates)), 4),
            "nli_mean_entail_prob": round(float(np.mean(doc_mean_entail)), 4),
            "nli_faithfulness": round(float(np.mean(doc_faithfulness)), 4),
            "nli_contradiction_rate": round(float(np.mean(doc_contra_rates)), 4),
        }
        if return_details:
            return summary_metrics, detailed_docs
        return summary_metrics


nli_scorer = NLIFactualityScorer()


def evaluate_predictions(sources, references, predictions, return_nli_details: bool = False):
    \"\"\"Computes ROUGE-1/2/L, BERTScore P/R/F1, and Sliding-Window NLI Factuality.\"\"\"
    safe_preds = [p if p and p.strip() else "No summary generated." for p in predictions]

    # 1. ROUGE
    rouge_res = rouge_metric.compute(
        predictions=safe_preds,
        references=references,
        use_stemmer=True,
    )

    # 2. BERTScore
    P, R, F1 = bert_score_fn(
        safe_preds,
        references,
        model_type=BERTSCORE_MODEL,
        lang="en",
        device=DEVICE,
        batch_size=32,
        verbose=False,
    )
    free_gpu()

    # 3. NLI Factuality
    nli_out = nli_scorer.score_batch(sources, safe_preds, batch_size=64, return_details=return_nli_details)
    if return_nli_details:
        nli_metrics, nli_details = nli_out
    else:
        nli_metrics, nli_details = nli_out, None
    nli_scorer.unload()

    metrics = {
        "rouge1": round(float(rouge_res["rouge1"]), 4),
        "rouge2": round(float(rouge_res["rouge2"]), 4),
        "rougeL": round(float(rouge_res["rougeL"]), 4),
        "bertscore_p": round(float(P.mean().item()), 4),
        "bertscore_r": round(float(R.mean().item()), 4),
        "bertscore_f1": round(float(F1.mean().item()), 4),
        **nli_metrics,
    }
    metrics["composite_score"] = round(composite_score(metrics), 4)
    metrics["meets_targets"] = meets_targets(metrics)

    if return_nli_details:
        return metrics, nli_details
    return metrics


@torch.inference_mode()
def generate_summaries(model, tokenizer, dialogues, gen_kwargs: dict, batch_size: int = 16):
    from transformers import GenerationConfig

    model.eval()
    # Build a clean GenerationConfig so model-baked defaults (e.g., max_length=20 or
    # early_stopping=True on BART) never conflict with greedy/top-p/max_new_tokens.
    base_cfg = model.generation_config
    clean_cfg = GenerationConfig(
        bos_token_id=base_cfg.bos_token_id if base_cfg.bos_token_id is not None else tokenizer.bos_token_id,
        eos_token_id=base_cfg.eos_token_id if base_cfg.eos_token_id is not None else tokenizer.eos_token_id,
        pad_token_id=base_cfg.pad_token_id if base_cfg.pad_token_id is not None else tokenizer.pad_token_id,
        decoder_start_token_id=(
            base_cfg.decoder_start_token_id
            if base_cfg.decoder_start_token_id is not None
            else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2)
        ),
        forced_bos_token_id=getattr(base_cfg, "forced_bos_token_id", None),
        **gen_kwargs,
    )

    outputs = []
    t0 = time.time()
    for i in range(0, len(dialogues), batch_size):
        batch_texts = dialogues[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            max_length=MAX_INPUT_LENGTH,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(DEVICE)
        with torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=(DEVICE == "cuda")):
            gen_ids = model.generate(**enc, generation_config=clean_cfg)
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        outputs.extend([clean_text(d) for d in decoded])
    elapsed = time.time() - t0
    latency_per_doc = round(elapsed / max(len(dialogues), 1), 3)
    return outputs, latency_per_doc

print("Evaluation engine initialized successfully.")"""
    ),
    make_code_cell(
        """# Cell 6: Phase 1 — Baselines (Extractive TF-IDF, Zero-Shot BART-base, Zero-Shot BART-large-cnn)
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

results = load_results()
completed = get_completed_ids(results)

val_sources = list(val_eval_ds["dialogue"])
val_refs = list(val_eval_ds["soap"])

# 1A. Extractive TF-IDF Baseline
if "baseline_tfidf" not in completed:
    print("\\n=== Running Baseline 1: Extractive TF-IDF ===")
    t0 = time.time()
    tfidf_preds = []
    for doc in val_sources:
        sents = [s.strip() for s in nltk.sent_tokenize(doc) if len(s.split()) >= 5]
        if len(sents) <= 6:
            tfidf_preds.append(" ".join(sents))
            continue
        vec = TfidfVectorizer(stop_words="english")
        try:
            X = vec.fit_transform(sents)
            scores = np.asarray(X.sum(axis=1)).ravel()
            top_idx = sorted(np.argsort(scores)[-8:].tolist())
            tfidf_preds.append(" ".join(sents[i] for i in top_idx))
        except ValueError:
            tfidf_preds.append(" ".join(sents[:6]))
    latency = round((time.time() - t0) / len(val_sources), 4)
    metrics = evaluate_predictions(val_sources, val_refs, tfidf_preds)
    row = {
        "run_id": "baseline_tfidf",
        "phase": "baseline",
        "label": "Extractive TF-IDF Baseline",
        "model_name": "tfidf-extractive",
        "split": f"validation[:{len(val_eval_ds)}]",
        "lr": None,
        "epochs": 0,
        "decoding": "extractive",
        "latency_s": latency,
        **metrics,
    }
    results.append(row)
    save_results(results)
    print("TF-IDF Baseline:", json.dumps(metrics, indent=2))
else:
    print("Skipping baseline_tfidf (already completed).")

# 1B & 1C. Zero-Shot Seq2Seq Baselines
ZERO_SHOT_BASELINES = [
    ("baseline_bart_base_zs", "Zero-Shot BART-base", "facebook/bart-base", 16),
    ("baseline_bart_large_cnn_zs", "Zero-Shot BART-large-CNN", "facebook/bart-large-cnn", 8),
]

default_beam_kwargs = {
    "max_new_tokens": GEN_MAX_NEW_TOKENS,
    "min_new_tokens": 60,
    "num_beams": 4,
    "no_repeat_ngram_size": 3,
    "early_stopping": True,
}

for run_id, label, model_name, bs in ZERO_SHOT_BASELINES:
    if run_id in completed:
        print(f"Skipping {run_id} (already completed).")
        continue
    print(f"\\n=== Running Baseline: {label} ({model_name}) ===")
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(DEVICE)
    preds, latency = generate_summaries(mdl, tok, val_sources, default_beam_kwargs, batch_size=bs)
    del mdl, tok
    free_gpu()
    metrics = evaluate_predictions(val_sources, val_refs, preds)
    row = {
        "run_id": run_id,
        "phase": "baseline",
        "label": label,
        "model_name": model_name,
        "split": f"validation[:{len(val_eval_ds)}]",
        "lr": None,
        "epochs": 0,
        "decoding": "beam4",
        "latency_s": latency,
        **metrics,
    }
    results.append(row)
    save_results(results)
    print(f"{label} Metrics:", json.dumps(metrics, indent=2))

print("\\nPhase 1 Baselines complete!")"""
    ),
    make_code_cell(
        """# Cell 7: Phase 2 — Automated Iterative Fine-Tuning Loop (Resumable & Threshold-Driven)
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

results = load_results()
completed = get_completed_ids(results)

# Restore current best score from Drive if resuming
best_meta = {}
if os.path.exists(BEST_META_JSON):
    with open(BEST_META_JSON, "r", encoding="utf-8") as f:
        best_meta = json.load(f)
best_composite = best_meta.get("composite_score", -1.0)
threshold_achieved = any(
    r.get("phase") == "finetune" and r.get("meets_targets", False)
    for r in results
)

# Dynamically handle transformers v4 vs v5 argument names
train_arg_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
eval_strat_key = "eval_strategy" if "eval_strategy" in train_arg_params else "evaluation_strategy"
trainer_params = inspect.signature(Seq2SeqTrainer.__init__).parameters
tok_param_key = "processing_class" if "processing_class" in trainer_params else "tokenizer"

for cfg in EXPERIMENT_LADDER:
    run_id = cfg["run_id"]
    if run_id in completed:
        print(f"Skipping {run_id} (already completed and saved on Drive).")
        continue

    if threshold_achieved and not cfg["required_for_report"]:
        print(
            f"Target thresholds already achieved and '{run_id}' is optional escalation -> "
            f"stopping training escalation early!"
        )
        break

    print("\\n" + "=" * 75)
    print(f"Starting Fine-Tuning Run: {cfg['label']} ({run_id})")
    print(f"Model: {cfg['model_name']} | LR: {cfg['lr']} | Epochs: {cfg['epochs']} | LS: {cfg['label_smoothing']}")
    print("=" * 75)

    run_local_dir = os.path.join(LOCAL_WORK_DIR, run_id)
    if os.path.exists(run_local_dir):
        shutil.rmtree(run_local_dir)

    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_name"])
        if cfg["grad_ckpt"]:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False

        def tokenize_batch(batch):
            model_inputs = tokenizer(
                batch["dialogue"],
                max_length=MAX_INPUT_LENGTH,
                truncation=True,
            )
            labels = tokenizer(
                text_target=batch["soap"],
                max_length=MAX_TARGET_LENGTH,
                truncation=True,
            )
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs

        train_tok = dataset["train"].map(
            tokenize_batch,
            batched=True,
            remove_columns=dataset["train"].column_names,
            desc=f"Tokenizing train ({run_id})",
        )
        val_tok = dataset["validation"].map(
            tokenize_batch,
            batched=True,
            remove_columns=dataset["validation"].column_names,
            desc=f"Tokenizing val ({run_id})",
        )

        data_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            pad_to_multiple_of=8,
        )

        training_kwargs = {
            "output_dir": run_local_dir,
            eval_strat_key: "epoch",
            "save_strategy": "epoch",
            "learning_rate": cfg["lr"],
            "per_device_train_batch_size": cfg["batch_size"],
            "per_device_eval_batch_size": cfg["batch_size"] * 2,
            "gradient_accumulation_steps": cfg["grad_accum"],
            "num_train_epochs": cfg["epochs"],
            "weight_decay": cfg["weight_decay"],
            "label_smoothing_factor": cfg["label_smoothing"],
            "lr_scheduler_type": "cosine",
            "bf16": USE_BF16,
            "fp16": USE_FP16,
            "logging_steps": 50,
            "save_total_limit": 1,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "predict_with_generate": False,
            "dataloader_num_workers": 2,
            "report_to": "none",
            "seed": SEED,
        }
        if "warmup_ratio" in train_arg_params:
            training_kwargs["warmup_ratio"] = cfg["warmup_ratio"]
        else:
            training_kwargs["warmup_steps"] = 100
        training_args = Seq2SeqTrainingArguments(**training_kwargs)

        trainer_kwargs = {
            "model": model,
            "args": training_args,
            "train_dataset": train_tok,
            "eval_dataset": val_tok,
            "data_collator": data_collator,
            tok_param_key: tokenizer,
            "callbacks": [EarlyStoppingCallback(early_stopping_patience=2)],
        }
        trainer = Seq2SeqTrainer(**trainer_kwargs)

        t_train_start = time.time()
        train_out = trainer.train()
        train_minutes = round((time.time() - t_train_start) / 60.0, 2)

        # Save training loss history for report learning curves
        history_path = os.path.join(DRIVE_DIR, f"history_{run_id}.json")
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(trainer.state.log_history, f, indent=2)

        # Evaluate best checkpoint from this run on validation subset
        best_model = trainer.model
        if cfg["grad_ckpt"] and hasattr(best_model, "gradient_checkpointing_disable"):
            best_model.gradient_checkpointing_disable()
        best_model.config.use_cache = True
        eval_bs = 16 if "base" in cfg["model_name"] else 8
        preds, latency = generate_summaries(
            best_model, tokenizer, val_sources, default_beam_kwargs, batch_size=eval_bs
        )

        # Free trainer/model before BERTScore + NLI to keep peak VRAM low
        temp_save_dir = os.path.join(LOCAL_WORK_DIR, f"saved_{run_id}")
        if os.path.exists(temp_save_dir):
            shutil.rmtree(temp_save_dir)
        best_model.save_pretrained(temp_save_dir)
        tokenizer.save_pretrained(temp_save_dir)

        del trainer, model, best_model, tokenizer, train_tok, val_tok
        free_gpu()

        metrics = evaluate_predictions(val_sources, val_refs, preds)
        row = {
            "run_id": run_id,
            "phase": "finetune",
            "label": cfg["label"],
            "model_name": cfg["model_name"],
            "split": f"validation[:{len(val_eval_ds)}]",
            "lr": cfg["lr"],
            "epochs": cfg["epochs"],
            "label_smoothing": cfg["label_smoothing"],
            "train_minutes": train_minutes,
            "train_loss": round(float(train_out.training_loss), 4),
            "decoding": "beam4",
            "latency_s": latency,
            **metrics,
        }
        results.append(row)
        save_results(results)
        completed.add(run_id)

        print(f"\\n>>> Completed {run_id} in {train_minutes} min:")
        print(json.dumps(metrics, indent=2))

        # Promote to BEST_MODEL_DIR on Google Drive if this run is our new champion
        if metrics["composite_score"] > best_composite:
            best_composite = metrics["composite_score"]
            if os.path.exists(BEST_MODEL_DIR):
                shutil.rmtree(BEST_MODEL_DIR)
            shutil.copytree(temp_save_dir, BEST_MODEL_DIR)
            best_meta = row
            with open(BEST_META_JSON, "w", encoding="utf-8") as f:
                json.dump(best_meta, f, indent=2)
            print(f"*** NEW BEST MODEL saved to Drive: {BEST_MODEL_DIR} (composite={best_composite}) ***")

        if metrics["meets_targets"]:
            threshold_achieved = True
            print("*** ALL TARGET THRESHOLDS MET! ***")

        # Clean up local disk space
        shutil.rmtree(run_local_dir, ignore_errors=True)
        shutil.rmtree(temp_save_dir, ignore_errors=True)

    except Exception as e:
        print(f"ERROR in {run_id}: {e}")
        traceback.print_exc()
        free_gpu()
        shutil.rmtree(run_local_dir, ignore_errors=True)
        continue

print("\\nPhase 2 Fine-Tuning Loop finished!")
print("Best model metadata:", json.dumps(best_meta, indent=2))"""
    ),
    make_code_cell(
        """# Cell 8: Phase 3 — Decoding Strategy Comparison on Full Test Split (250 Dialogues)
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

assert os.path.exists(BEST_MODEL_DIR), "Best model directory not found! Make sure Phase 2 succeeded."
with open(BEST_META_JSON, "r", encoding="utf-8") as f:
    best_meta = json.load(f)

print(f"Loading champion model from Drive: {best_meta['label']} ({BEST_MODEL_DIR})")
best_tok = AutoTokenizer.from_pretrained(BEST_MODEL_DIR)
best_mdl = AutoModelForSeq2SeqLM.from_pretrained(BEST_MODEL_DIR).to(DEVICE)

test_sources = list(test_eval_ds["dialogue"])
test_refs = list(test_eval_ds["soap"])
test_bs = 16 if "base" in best_meta["model_name"] else 8

DECODING_STRATEGIES = [
    (
        "decode_greedy",
        "Greedy Decoding",
        {
            "max_new_tokens": GEN_MAX_NEW_TOKENS,
            "min_new_tokens": 60,
            "num_beams": 1,
            "do_sample": False,
            "no_repeat_ngram_size": 3,
        },
    ),
    (
        "decode_top_p",
        "Top-p Sampling (p=0.9, T=0.7)",
        {
            "max_new_tokens": GEN_MAX_NEW_TOKENS,
            "min_new_tokens": 60,
            "num_beams": 1,
            "do_sample": True,
            "top_p": 0.9,
            "temperature": 0.7,
            "no_repeat_ngram_size": 3,
        },
    ),
    (
        "decode_beam4",
        "Beam Search (beams=4, lp=1.0)",
        {
            "max_new_tokens": GEN_MAX_NEW_TOKENS,
            "min_new_tokens": 60,
            "num_beams": 4,
            "length_penalty": 1.0,
            "no_repeat_ngram_size": 3,
            "early_stopping": True,
        },
    ),
    (
        "decode_beam6_faithful",
        "Beam Search (beams=6, lp=0.85)",
        {
            "max_new_tokens": GEN_MAX_NEW_TOKENS,
            "min_new_tokens": 60,
            "num_beams": 6,
            "length_penalty": 0.85,
            "no_repeat_ngram_size": 3,
            "early_stopping": True,
        },
    ),
]

results = load_results()
completed = get_completed_ids(results)
decoding_rows = [r for r in results if r.get("phase") == "decoding_test"]

best_test_strategy = None
best_test_comp = -1.0
best_test_preds = None

for dec_id, dec_label, gen_kwargs in DECODING_STRATEGIES:
    full_run_id = f"{best_meta['run_id']}_{dec_id}"
    print(f"\\n=== Test Evaluation: {dec_label} ({len(test_sources)} dialogues) ===")
    torch.manual_seed(SEED)
    preds, latency = generate_summaries(best_mdl, best_tok, test_sources, gen_kwargs, batch_size=test_bs)

    # Temporarily move generator to CPU during NLI/BERTScore to maximize VRAM headroom
    best_mdl.to("cpu")
    free_gpu()

    metrics, nli_details = evaluate_predictions(
        test_sources, test_refs, preds, return_nli_details=True
    )
    best_mdl.to(DEVICE)

    row = {
        "run_id": full_run_id,
        "phase": "decoding_test",
        "label": f"{best_meta['label']} — {dec_label}",
        "model_name": best_meta["model_name"],
        "split": f"test[{len(test_sources)}]",
        "lr": best_meta.get("lr"),
        "epochs": best_meta.get("epochs"),
        "decoding": dec_id,
        "latency_s": latency,
        **metrics,
    }

    # Replace if re-run, otherwise append
    results = [r for r in results if r["run_id"] != full_run_id]
    results.append(row)
    save_results(results)

    decoding_rows = [r for r in decoding_rows if r["run_id"] != full_run_id]
    decoding_rows.append(row)
    pd.DataFrame(decoding_rows).to_csv(DECODING_CSV, index=False)

    print(f"{dec_label} Test Metrics:", json.dumps(metrics, indent=2))

    if metrics["composite_score"] > best_test_comp:
        best_test_comp = metrics["composite_score"]
        best_test_strategy = row
        best_test_preds = [
            {
                "index": i,
                "dialogue": test_sources[i],
                "reference_soap": test_refs[i],
                "generated_soap": preds[i],
                "sentence_factuality": nli_details[i],
            }
            for i in range(len(test_sources))
        ]

del best_mdl, best_tok
free_gpu()

if best_test_preds is not None:
    with open(TEST_PREDS_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_meta,
                "best_decoding": best_test_strategy,
                "predictions": best_test_preds,
            },
            f,
            indent=2,
        )
    print(f"\\nSaved full test predictions + sentence-level NLI annotations to {TEST_PREDS_JSON}")"""
    ),
    make_code_cell(
        """# Cell 9: Phase 4 — Summary Tables & Publication-Ready Charts (Saved to Drive)
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk")
df = pd.read_csv(RESULTS_CSV)

print("\\n================ ALL EXPERIMENT RESULTS ================")
display_cols = [
    "phase", "label", "rouge1", "rouge2", "rougeL",
    "bertscore_f1", "nli_entailment_rate", "nli_faithfulness",
    "nli_contradiction_rate", "composite_score", "meets_targets", "latency_s"
]
display_cols = [c for c in display_cols if c in df.columns]
print(df[display_cols].to_string(index=False))

# Chart 1: Baselines vs Fine-Tuned Models (Validation)
val_df = df[df["phase"].isin(["baseline", "finetune"])].copy()
if not val_df.empty:
    fig, ax = plt.subplots(figsize=(13, 6))
    plot_metrics = ["rouge1", "rouge2", "rougeL", "bertscore_f1", "nli_faithfulness"]
    melted = val_df.melt(id_vars=["label"], value_vars=plot_metrics, var_name="Metric", value_name="Score")
    sns.barplot(data=melted, x="label", y="Score", hue="Metric", ax=ax)
    ax.set_title("Baselines vs. Fine-Tuned Medical SOAP Summarizers (Validation)")
    ax.set_xlabel("")
    ax.set_ylabel("Score (0 - 1)")
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=25, ha="right")
    ax.legend(loc="lower right", ncol=3, fontsize=10)
    plt.tight_layout()
    chart1_path = os.path.join(DRIVE_DIR, "plots", "model_comparison.png")
    plt.savefig(chart1_path, dpi=200)
    plt.show()
    print("Saved:", chart1_path)

# Chart 2: Decoding Strategy Trade-off (Test Split)
dec_df = df[df["phase"] == "decoding_test"].copy()
if not dec_df.empty:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    plot_metrics = ["rougeL", "bertscore_f1", "nli_entailment_rate", "nli_faithfulness"]
    melted = dec_df.melt(id_vars=["decoding"], value_vars=plot_metrics, var_name="Metric", value_name="Score")
    sns.barplot(data=melted, x="decoding", y="Score", hue="Metric", ax=ax)
    ax.set_title("Decoding Strategy Trade-Offs on Full Test Set (250 SOAP Notes)")
    ax.set_xlabel("Decoding Strategy")
    ax.set_ylabel("Score (0 - 1)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", ncol=2, fontsize=10)
    plt.tight_layout()
    chart2_path = os.path.join(DRIVE_DIR, "plots", "decoding_tradeoff.png")
    plt.savefig(chart2_path, dpi=200)
    plt.show()
    print("Saved:", chart2_path)

# Chart 3: Sentence-Level Factuality Distribution on Best Test Predictions
if os.path.exists(TEST_PREDS_JSON):
    with open(TEST_PREDS_JSON, "r", encoding="utf-8") as f:
        pred_bundle = json.load(f)
    statuses = [
        s["status"]
        for item in pred_bundle["predictions"]
        for s in item["sentence_factuality"]
    ]
    entail_probs = [
        s["entail_prob"]
        for item in pred_bundle["predictions"]
        for s in item["sentence_factuality"]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    status_counts = pd.Series(statuses).value_counts().reindex(["supported", "unverified", "contradicted"], fill_value=0)
    colors = ["#2ecc71", "#f1c40f", "#e74c3c"]
    axes[0].bar(status_counts.index, status_counts.values, color=colors)
    axes[0].set_title(f"Sentence-Level NLI Verdicts (n={len(statuses)})")
    axes[0].set_ylabel("Sentence Count")
    for i, v in enumerate(status_counts.values):
        axes[0].text(i, v + max(status_counts.values) * 0.02, f"{v} ({100*v/max(len(statuses),1):.1f}%)", ha="center", fontsize=11)

    sns.histplot(entail_probs, bins=25, kde=True, ax=axes[1], color="#3498db")
    axes[1].axvline(0.5, color="#e74c3c", linestyle="--", label="Entailment Threshold (0.5)")
    axes[1].set_title("Distribution of Sentence Entailment Probabilities")
    axes[1].set_xlabel("Max Chunk Entailment Probability")
    axes[1].legend()
    plt.tight_layout()
    chart3_path = os.path.join(DRIVE_DIR, "plots", "factuality_distribution.png")
    plt.savefig(chart3_path, dpi=200)
    plt.show()
    print("Saved:", chart3_path)

print("\\nALL DONE! Everything is saved safely in:", DRIVE_DIR)"""
    ),
]


def main():
    # Load existing metadata so we preserve Colab L4 High-RAM GPU config
    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        existing = json.load(f)

    # AST syntax check every single code cell before saving!
    for idx, cell in enumerate(CELLS):
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            try:
                ast.parse(src)
            except SyntaxError as e:
                raise SyntaxError(f"Syntax error in cell {idx}: {e}") from e

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": existing.get("metadata", {
            "colab": {"provenance": [], "machine_shape": "hm", "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        }),
        "cells": CELLS,
    }

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    print(f"Successfully wrote {len(CELLS)} cells (all AST-verified) to {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
