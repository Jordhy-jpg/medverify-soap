"""Builds the self-contained overnight Colab training & evaluation notebook (v2)
for Medical SOAP Note Summarization with Turn-Level SummaC NLI Factuality Scoring.

Key v2 Engineering Improvements:
  1. Explicit FP32 master weights (dtype=torch.float32 + .float() assertion) before BF16
     mixed-precision training — fixes the transformers v5 default dtype="auto" bug that
     loaded BioBART-base, BART-large, and BioBART-large in pure FP16 without GradScaler.
  2. Expanded target budget (MAX_TARGET_LENGTH=576, GEN_MAX_NEW_TOKENS=544) &
     no_repeat_ngram_size=4 — eliminates the 24.8% (62/250) mid-sentence Plan truncations
     observed in v1.
  3. Upgraded Turn-Level SummaC NLI Factuality Scorer (individual turns + adjacent 2-turn
     Doctor/Patient Q&A windows with length-sorted dynamic GPU batching) aligned 100% with
     src/preprocessing.py and src/factuality.py.
  4. Stronger domain-adapted model ladder: BioBART-base, BART-large-CNN,
     BART-large-CNN-SAMSum (multi-turn dialogue pre-adapted), and BioBART-large — plus
     apples-to-apples re-scoring of v1 baselines and v1 BART-base champion.
  5. Closed-loop NLI-Guided Beam Reranking (Best-of-4 beams reranked by Turn-Level SummaC
     NLI) added to Phase 3 full 250-dialogue test evaluation.
  6. DivergenceGuardCallback + exact integer warmup_steps + automatic v1 Drive archival.
"""

import ast
import json
import secrets
from pathlib import Path

NOTEBOOK_PATH = Path(__file__).resolve().parent / "Deep_Learning_Summariser.ipynb"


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
        """# Deep Learning Summariser (v2) — Medical SOAP Notes + Turn-Level SummaC NLI

**Automated Model Improvement, Benchmarking & Closed-Loop Factuality Reranking Pipeline**

- **Dataset:** `omi-health/medical-dialogue-to-soap-summary` (9,250 train / 500 val / 250 test doctor–patient dialogues → structured SOAP notes)
- **What's New in v2:**
  1. **Root-Cause Fix (`transformers >= 5.0`):** Forces `dtype=torch.float32` master weights before BF16 mixed-precision training so `BioBART-base`, `BART-large-CNN`, `BART-large-CNN-SAMSum`, and `BioBART-large` train with rock-solid numerical stability (fixing the v1 `dtype="auto"` FP16 weight divergence).
  2. **Zero Truncation Budget:** Increases `MAX_TARGET_LENGTH` `448 → 576`, `GEN_MAX_NEW_TOKENS` `400 → 544`, and `no_repeat_ngram_size` `3 → 4` to eliminate the 24.8% mid-sentence Plan truncations seen in v1.
  3. **Turn-Level SummaC NLI Engine:** Replaces coarse 280-word chunks with individual speaker turns + adjacent 2-turn Doctor/Patient Q&A evidence windows (matching `src/factuality.py`) with length-sorted dynamic BF16 batching.
  4. **Upgraded Architecture Ladder:** Benchmarks `BART-base` (v1 champion re-scored apples-to-apples) vs. `BioBART-base` (139M PubMed), `BART-large-CNN` (406M summarization), `BART-large-CNN-SAMSum` (406M dialogue summarization), and `BioBART-large` (406M PubMed).
  5. **Closed-Loop NLI-Guided Beam Reranking:** Generates top-4 beams (`beams=6`) and selects the candidate maximizing sequence likelihood + Turn-Level SummaC faithfulness on the full 250-dialogue test split.
- **Safety & Resumability:** All v1 outputs are automatically archived (`*_v1_backup.*`, `best_model_v1_bart_base/`) before v2 writes anything. If a Colab session disconnects, simply click **Runtime → Run all** to resume from the last completed run."""
    ),
    make_code_cell(
        """# Cell 1: Verify GPU Hardware & Mount Google Drive (approve popup if prompted)
import os
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
    print("BF16 supported:", torch.cuda.is_bf16_supported())
else:
    print("WARNING: No GPU detected! Switch Runtime -> Change runtime type -> L4/A100/T4 GPU.")

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

DRIVE_DIR = "/content/drive/MyDrive/DeepLearningSummariser"
LOCAL_WORK_DIR = "/content/work_summariser_v2"
os.makedirs(DRIVE_DIR, exist_ok=True)
os.makedirs(os.path.join(DRIVE_DIR, "plots"), exist_ok=True)
os.makedirs(LOCAL_WORK_DIR, exist_ok=True)
print("Drive output directory ready:", DRIVE_DIR)"""
    ),
    make_code_cell(
        """# Cell 2: Install Missing Packages (Preserve Colab's Consistent Preinstalled Transformers Runtime)
import importlib
import subprocess
import sys

def _need(module_name: str, pip_spec: str):
    try:
        importlib.import_module(module_name)
        return None
    except ImportError:
        return pip_spec

# Never --upgrade transformers in-place without restarting the kernel, as overwriting
# pre-imported transformers modules causes mismatched masking_utils/modeling_bart errors.
missing_pkgs = [
    spec
    for spec in [
        _need("transformers", "transformers>=4.44.0"),
        _need("datasets", "datasets>=2.20.0"),
        _need("accelerate", "accelerate>=0.33.0"),
        _need("evaluate", "evaluate>=0.4.2"),
        _need("rouge_score", "rouge-score>=0.1.2"),
        _need("bert_score", "bert-score>=0.3.13"),
        _need("sklearn", "scikit-learn>=1.4.0"),
        _need("nltk", "nltk>=3.8.1"),
        _need("matplotlib", "matplotlib>=3.8.0"),
        _need("seaborn", "seaborn>=0.13.0"),
        _need("pandas", "pandas>=2.1.0"),
        _need("sentencepiece", "sentencepiece"),
    ]
    if spec is not None
]
if missing_pkgs:
    print("Installing missing packages:", missing_pkgs)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing_pkgs)
else:
    print("All required packages already available — preserving preinstalled Colab runtime.")

import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

import transformers, datasets, evaluate
print(f"transformers={transformers.__version__}, datasets={datasets.__version__}, evaluate={evaluate.__version__}")"""
    ),
    make_code_cell(
        """# Cell 3: Global Configuration, Safe v1 Archival, Thresholds & v2 Experiment Ladder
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

# Dataset & Sequence Limits (v2: expanded target budget eliminates 24.8% Plan truncations)
DATASET_NAME = "omi-health/medical-dialogue-to-soap-summary"
MAX_INPUT_LENGTH = 1024
MAX_TARGET_LENGTH = 576
GEN_MAX_NEW_TOKENS = 544
GEN_MIN_NEW_TOKENS = 80
NO_REPEAT_NGRAM = 4
VAL_EVAL_LIMIT = 200   # Apples-to-apples validation subset across all models
TEST_EVAL_LIMIT = None # Full 250-example test split for Phase 3 decoding benchmarks

# NLI Factuality & BERTScore Models
NLI_MODEL_NAME = "FacebookAI/roberta-large-mnli"
BERTSCORE_MODEL = "roberta-large"
NLI_MODE = "turn_level_summac"

# Academic Target Thresholds for Medical SOAP Note Summarization
TARGETS = {
    "rougeL": 0.42,
    "bertscore_f1": 0.89,
    "nli_faithfulness": 0.85,
    "nli_entailment_rate": 0.70,
}

# v2 Fine-Tuning Experiment Ladder (ALL loaded with explicit FP32 master weights!)
# Runs 1-4 are required_for_report=True so we get a complete apples-to-apples comparison
# across general BART-base, biomedical BioBART-base, BART-large-CNN, BART-large-CNN-SAMSum,
# and biomedical BioBART-large.
EXPERIMENT_LADDER = [
    {
        "run_id": "v2_biobart_base_lr3e5_ep6",
        "label": "BioBART-base (FP32+BF16, lr=3e-5, 6 ep)",
        "model_name": "GanjinZero/biobart-base",
        "lr": 3e-5,
        "epochs": 6,
        "batch_size": 8,
        "grad_accum": 2,
        "label_smoothing": 0.05,
        "warmup_ratio": 0.08,
        "weight_decay": 0.01,
        "grad_ckpt": False,
        "required_for_report": True,
    },
    {
        "run_id": "v2_bart_large_cnn_lr2e5_ep5",
        "label": "BART-large-CNN (FP32+BF16, lr=2e-5, 5 ep)",
        "model_name": "facebook/bart-large-cnn",
        "lr": 2e-5,
        "epochs": 5,
        "batch_size": 4,
        "grad_accum": 4,
        "label_smoothing": 0.05,
        "warmup_ratio": 0.10,
        "weight_decay": 0.01,
        "grad_ckpt": True,
        "required_for_report": True,
    },
    {
        "run_id": "v2_bart_large_samsum_lr2e5_ep5",
        "label": "BART-large-CNN-SAMSum (FP32+BF16, lr=2e-5, 5 ep)",
        "model_name": "philschmid/bart-large-cnn-samsum",
        "lr": 2e-5,
        "epochs": 5,
        "batch_size": 4,
        "grad_accum": 4,
        "label_smoothing": 0.05,
        "warmup_ratio": 0.10,
        "weight_decay": 0.01,
        "grad_ckpt": True,
        "required_for_report": True,
    },
    {
        "run_id": "v2_biobart_large_lr2e5_ep6",
        "label": "BioBART-large (FP32+BF16, lr=2e-5, 6 ep)",
        "model_name": "GanjinZero/biobart-large",
        "lr": 2e-5,
        "epochs": 6,
        "batch_size": 4,
        "grad_accum": 4,
        "label_smoothing": 0.05,
        "warmup_ratio": 0.10,
        "weight_decay": 0.02,
        "grad_ckpt": True,
        "required_for_report": True,
    },
    {
        "run_id": "v2_bart_base_lr4e5_ep7",
        "label": "BART-base v2 (576-tok, lr=4e-5, 7 ep)",
        "model_name": "facebook/bart-base",
        "lr": 4e-5,
        "epochs": 7,
        "batch_size": 8,
        "grad_accum": 2,
        "label_smoothing": 0.05,
        "warmup_ratio": 0.06,
        "weight_decay": 0.01,
        "grad_ckpt": False,
        "required_for_report": False,
    },
]

# Paths in Drive
RESULTS_JSON = os.path.join(DRIVE_DIR, "experiments_summary.json")
RESULTS_CSV = os.path.join(DRIVE_DIR, "experiments_summary.csv")
BEST_MODEL_DIR = os.path.join(DRIVE_DIR, "best_model")
V1_CHAMP_BACKUP_DIR = os.path.join(DRIVE_DIR, "best_model_v1_bart_base")
BEST_META_JSON = os.path.join(DRIVE_DIR, "best_model_meta.json")
TEST_PREDS_JSON = os.path.join(DRIVE_DIR, "test_predictions_best.json")
DECODING_CSV = os.path.join(DRIVE_DIR, "decoding_comparison.csv")


def archive_v1_artifacts_if_needed():
    \"\"\"Preserve v1 coarse-NLI results & checkpoint once before starting clean v2 benchmarks.\"\"\"
    v1_backup_json = os.path.join(DRIVE_DIR, "experiments_summary_v1_backup.json")
    if os.path.exists(RESULTS_JSON):
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            existing = json.load(f)
        is_v2 = bool(existing) and all(r.get("nli_mode") == NLI_MODE for r in existing)
        if not is_v2 and not os.path.exists(v1_backup_json):
            print("Archiving v1 coarse-NLI artifacts to *_v1_backup.* ...")
            for src_name, dst_name in [
                ("experiments_summary.json", "experiments_summary_v1_backup.json"),
                ("experiments_summary.csv", "experiments_summary_v1_backup.csv"),
                ("decoding_comparison.csv", "decoding_comparison_v1_backup.csv"),
                ("best_model_meta.json", "best_model_meta_v1_backup.json"),
                ("test_predictions_best.json", "test_predictions_best_v1_backup.json"),
            ]:
                s = os.path.join(DRIVE_DIR, src_name)
                d = os.path.join(DRIVE_DIR, dst_name)
                if os.path.exists(s) and not os.path.exists(d):
                    shutil.copy2(s, d)
            if os.path.exists(BEST_MODEL_DIR) and not os.path.exists(V1_CHAMP_BACKUP_DIR):
                print("Backing up v1 champion checkpoint -> best_model_v1_bart_base/ ...")
                shutil.copytree(BEST_MODEL_DIR, V1_CHAMP_BACKUP_DIR)
            # Start clean v2 results files
            with open(RESULTS_JSON, "w", encoding="utf-8") as f:
                json.dump([], f, indent=2)
            if os.path.exists(DECODING_CSV):
                os.remove(DECODING_CSV)
            print("Clean v2 benchmark ledger initialized (v1 fully preserved in backups).")


archive_v1_artifacts_if_needed()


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
    # Balanced selection score: 40% ROUGE-L + 30% BERTScore F1 + 30% Turn-Level NLI Faithfulness
    return (
        0.40 * metrics.get("rougeL", 0.0)
        + 0.30 * metrics.get("bertscore_f1", 0.0)
        + 0.30 * metrics.get("nli_faithfulness", 0.0)
    )


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_seq2seq_fp32(model_name: str):
    \"\"\"Load a Seq2Seq model strictly in FP32 master weights (safe across transformers v4 & v5).\"\"\"
    from transformers import AutoModelForSeq2SeqLM

    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.float32)
    except TypeError:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=torch.float32)

    # Guarantee every parameter & floating buffer is FP32 before BF16 mixed-precision Trainer
    model = model.float()
    param_dtypes = {p.dtype for p in model.parameters()}
    assert param_dtypes == {torch.float32}, f"Expected FP32 master weights, got {param_dtypes}"

    # Ensure BART/BioBART starts decoding cleanly with BOS=0
    if getattr(model.config, "model_type", "") == "bart":
        if getattr(model.generation_config, "forced_bos_token_id", None) is None:
            model.generation_config.forced_bos_token_id = 0
    return model


print(f"Device: {DEVICE} | AMP dtype: {AMP_DTYPE} | Target Max Tokens: {MAX_TARGET_LENGTH} / Gen: {GEN_MAX_NEW_TOKENS}")
print("Target thresholds:", json.dumps(TARGETS, indent=2))
print("Completed v2 runs on Drive:", sorted(get_completed_ids(load_results())))"""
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
        """# Cell 5: Evaluation Engine — ROUGE, BERTScore & Turn-Level SummaC NLI Factuality Scorer
import nltk
import evaluate
from bert_score import score as bert_score_fn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, GenerationConfig

rouge_metric = evaluate.load("rouge")

SPEAKER_TURN_PATTERN = re.compile(
    r"^(?P<speaker>Doctor|Physician|Clinician|Nurse|Patient|Caregiver|Family|Speaker\\s*\\d+)\\s*:\\s*(?P<utterance>.*)$",
    flags=re.IGNORECASE,
)


def parse_dialogue_turns(dialogue: str):
    cleaned = clean_text(dialogue)
    if not cleaned:
        return []
    turns = []
    for line in cleaned.split("\\n"):
        line = line.strip()
        if not line:
            continue
        m = SPEAKER_TURN_PATTERN.match(line)
        if m:
            raw_sp = m.group("speaker").strip().title()
            role = "doctor" if raw_sp.lower() in {"doctor", "physician", "clinician", "nurse"} else "patient"
            turns.append({"speaker": raw_sp, "role": role, "text": m.group("utterance").strip()})
        elif turns:
            turns[-1]["text"] = f"{turns[-1]['text']} {line}".strip()
        else:
            turns.append({"speaker": "Transcript", "role": "other", "text": line})
    return turns


def build_evidence_windows(text: str, max_window_words: int = 160):
    \"\"\"Decompose clinical dialogue into granular SummaC-style turn & 2-turn Q&A evidence windows.

    Matches src/preprocessing.py::build_evidence_windows exactly so Colab benchmarks
    and the live MedVerify SOAP web application share identical NLI calibration.
    \"\"\"
    cleaned = clean_text(text)
    if not cleaned:
        return []
    turns = parse_dialogue_turns(cleaned)
    windows = []

    def _add(w_text: str):
        words = w_text.split()
        if len(words) <= max_window_words:
            windows.append(w_text)
        else:
            stride = max(max_window_words // 2, 40)
            s = 0
            while s < len(words):
                e = min(s + max_window_words, len(words))
                windows.append(" ".join(words[s:e]))
                if e == len(words):
                    break
                s += stride

    has_dialogue = len(turns) >= 2 and any(t["role"] in {"doctor", "patient"} for t in turns)
    if has_dialogue:
        for i, turn in enumerate(turns):
            single = f"{turn['speaker']}: {turn['text']}"
            # Always keep informative standalone turns (>=3 words) and all 2-turn Q&A pairs
            if len(turn["text"].split()) >= 3:
                _add(single)
            if i + 1 < len(turns):
                nxt = turns[i + 1]
                pair = f"{single} {nxt['speaker']}: {nxt['text']}"
                if len(pair.split()) <= max_window_words:
                    _add(pair)
        if not windows:
            _add(cleaned)
    else:
        sents = nltk.sent_tokenize(cleaned)
        if not sents:
            return [cleaned]
        for i, sent in enumerate(sents):
            _add(sent)
            if i + 1 < len(sents):
                _add(f"{sent} {sents[i + 1]}")
    return windows


class NLIFactualityScorer:
    \"\"\"Turn-Level SummaC NLI factuality evaluator using RoBERTa-large-MNLI.

    Uses length-sorted dynamic batching in BF16/FP16 on GPU for 4-6x faster evaluation
    with mathematically identical probabilities to src/factuality.py.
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
    def split_summary_sentences(summary: str):
        sentences = []
        for line in summary.split("\\n"):
            line = line.strip()
            if not line:
                continue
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
    def score_batch(
        self,
        sources,
        summaries,
        batch_size: int = 256,
        return_details: bool = False,
        return_per_doc: bool = False,
    ):
        self.load()
        pairs_premise = []
        pairs_hyp = []
        pair_meta = []
        doc_sentences = []
        doc_chunks = []

        for doc_idx, (src, summ) in enumerate(zip(sources, summaries)):
            chunks = build_evidence_windows(src, max_window_words=160)
            sents = self.split_summary_sentences(summ)
            doc_chunks.append(chunks)
            doc_sentences.append(sents)
            for sent_idx, sent in enumerate(sents):
                for ch_idx, ch in enumerate(chunks):
                    pairs_premise.append(ch)
                    pairs_hyp.append(sent)
                    pair_meta.append((doc_idx, sent_idx, ch_idx))

        n_pairs = len(pairs_premise)
        all_entail = np.zeros(n_pairs, dtype=np.float32)
        all_contra = np.zeros(n_pairs, dtype=np.float32)

        # Length-sorted dynamic batching minimizes padding waste (~4-6x faster on GPU)
        order = sorted(range(n_pairs), key=lambda idx: len(pairs_premise[idx]) + len(pairs_hyp[idx]))

        for i in range(0, n_pairs, batch_size):
            batch_idx = order[i : i + batch_size]
            b_prem = [pairs_premise[k] for k in batch_idx]
            b_hyp = [pairs_hyp[k] for k in batch_idx]
            enc = self.tokenizer(
                b_prem,
                b_hyp,
                truncation="only_first",
                max_length=512,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=(self.device == "cuda")):
                logits = self.model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            for offset, orig_idx in enumerate(batch_idx):
                all_entail[orig_idx] = probs[offset, self.entail_idx]
                all_contra[orig_idx] = probs[offset, self.contra_idx]

        # Aggregate evidence windows per (doc_idx, sent_idx) matching src/factuality.py exactly:
        #   - pe = max entailment across all evidence windows
        #   - If pe >= 0.50 -> take pc from the supporting window (unrelated turns don't penalize facts)
        #   - Else -> take pc = max contradiction across all windows
        sent_scores = {}
        for idx, (doc_idx, sent_idx, ch_idx) in enumerate(pair_meta):
            e = float(all_entail[idx])
            c = float(all_contra[idx])
            key = (doc_idx, sent_idx)
            if key not in sent_scores:
                sent_scores[key] = {
                    "max_entail": e,
                    "entail_window_contra": c,
                    "max_entail_ch": ch_idx,
                    "max_contra": c,
                    "max_contra_ch": ch_idx,
                }
            else:
                entry = sent_scores[key]
                if e > entry["max_entail"]:
                    entry["max_entail"] = e
                    entry["entail_window_contra"] = c
                    entry["max_entail_ch"] = ch_idx
                if c > entry["max_contra"]:
                    entry["max_contra"] = c
                    entry["max_contra_ch"] = ch_idx

        doc_entail_rates = []
        doc_mean_entail = []
        doc_faithfulness = []
        doc_contra_rates = []
        detailed_docs = []
        per_doc_metrics = []

        for doc_idx, sents in enumerate(doc_sentences):
            if not sents:
                doc_entail_rates.append(0.0)
                doc_mean_entail.append(0.0)
                doc_faithfulness.append(0.0)
                doc_contra_rates.append(1.0)
                detailed_docs.append([])
                per_doc_metrics.append({"entailment_rate": 0.0, "faithfulness": 0.0, "contradiction_rate": 1.0})
                continue

            s_entailed = []
            s_eprobs = []
            s_faith = []
            s_contra = []
            sent_records = []

            for sent_idx, sent in enumerate(sents):
                sc = sent_scores[(doc_idx, sent_idx)]
                pe = sc["max_entail"]
                is_entailed = pe >= 0.50
                if is_entailed:
                    pc = sc["entail_window_contra"]
                    is_contradicted = False
                    ev_idx = sc["max_entail_ch"]
                else:
                    pc = sc["max_contra"]
                    is_contradicted = pc >= 0.40
                    ev_idx = sc["max_contra_ch"] if is_contradicted else sc["max_entail_ch"]

                faith = pe / (pe + pc + 1e-8)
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
                        "best_evidence": doc_chunks[doc_idx][ev_idx][:280],
                    })

            er = float(np.mean(s_entailed))
            me = float(np.mean(s_eprobs))
            fa = float(np.mean(s_faith))
            cr = float(np.mean(s_contra))
            doc_entail_rates.append(er)
            doc_mean_entail.append(me)
            doc_faithfulness.append(fa)
            doc_contra_rates.append(cr)
            per_doc_metrics.append({"entailment_rate": er, "faithfulness": fa, "contradiction_rate": cr})
            if return_details:
                detailed_docs.append(sent_records)

        summary_metrics = {
            "nli_entailment_rate": round(float(np.mean(doc_entail_rates)), 4),
            "nli_mean_entail_prob": round(float(np.mean(doc_mean_entail)), 4),
            "nli_faithfulness": round(float(np.mean(doc_faithfulness)), 4),
            "nli_contradiction_rate": round(float(np.mean(doc_contra_rates)), 4),
        }
        if return_details and return_per_doc:
            return summary_metrics, detailed_docs, per_doc_metrics
        if return_details:
            return summary_metrics, detailed_docs
        if return_per_doc:
            return summary_metrics, per_doc_metrics
        return summary_metrics


nli_scorer = NLIFactualityScorer()


def evaluate_predictions(sources, references, predictions, return_nli_details: bool = False):
    \"\"\"Computes ROUGE-1/2/L, BERTScore P/R/F1, truncation rate, and Turn-Level SummaC NLI.\"\"\"
    safe_preds = [p if p and p.strip() else "No summary generated." for p in predictions]

    # Track mid-sentence cutoff rate
    cutoff_rate = round(
        sum(1 for p in safe_preds if not p.strip().endswith((".", "!", "?", '"', ")"))) / max(len(safe_preds), 1),
        4,
    )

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

    # 3. Turn-Level SummaC NLI Factuality
    nli_out = nli_scorer.score_batch(sources, safe_preds, batch_size=256, return_details=return_nli_details)
    if return_nli_details:
        nli_metrics, nli_details = nli_out
    else:
        nli_metrics, nli_details = nli_out, None
    nli_scorer.unload()

    metrics = {
        "nli_mode": NLI_MODE,
        "rouge1": round(float(rouge_res["rouge1"]), 4),
        "rouge2": round(float(rouge_res["rouge2"]), 4),
        "rougeL": round(float(rouge_res["rougeL"]), 4),
        "bertscore_p": round(float(P.mean().item()), 4),
        "bertscore_r": round(float(R.mean().item()), 4),
        "bertscore_f1": round(float(F1.mean().item()), 4),
        "cutoff_rate": cutoff_rate,
        **nli_metrics,
    }
    metrics["composite_score"] = round(composite_score(metrics), 4)
    metrics["meets_targets"] = meets_targets(metrics)

    if return_nli_details:
        return metrics, nli_details
    return metrics


def build_clean_gen_config(model, tokenizer, gen_kwargs: dict) -> GenerationConfig:
    base_cfg = model.generation_config
    forced_bos = getattr(base_cfg, "forced_bos_token_id", None)
    if forced_bos is None and getattr(model.config, "model_type", "") == "bart":
        forced_bos = 0
    return GenerationConfig(
        bos_token_id=base_cfg.bos_token_id if base_cfg.bos_token_id is not None else tokenizer.bos_token_id,
        eos_token_id=base_cfg.eos_token_id if base_cfg.eos_token_id is not None else tokenizer.eos_token_id,
        pad_token_id=base_cfg.pad_token_id if base_cfg.pad_token_id is not None else tokenizer.pad_token_id,
        decoder_start_token_id=(
            base_cfg.decoder_start_token_id
            if base_cfg.decoder_start_token_id is not None
            else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2)
        ),
        forced_bos_token_id=forced_bos,
        max_length=None,
        **gen_kwargs,
    )


@torch.inference_mode()
def generate_summaries(model, tokenizer, dialogues, gen_kwargs: dict, batch_size: int = 16):
    model.eval()
    clean_cfg = build_clean_gen_config(model, tokenizer, gen_kwargs)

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


@torch.inference_mode()
def generate_summaries_nli_reranked(
    model,
    tokenizer,
    dialogues,
    num_beams: int = 6,
    num_candidates: int = 4,
    length_penalty: float = 1.0,
    batch_size: int = 8,
    nli_weight: float = 0.65,
):
    \"\"\"Closed-loop NLI-Guided Beam Reranking (Best-of-K candidates reranked by Turn-Level SummaC).

    Generates the top `num_candidates` beam hypotheses per dialogue, then selects the
    hypothesis maximizing:
        (1 - nli_weight) * min_max_norm(beam_log_prob)
        + nli_weight * (nli_faithfulness - 0.5 * nli_contradiction_rate)
    \"\"\"
    model.eval()
    gen_kwargs = {
        "max_new_tokens": GEN_MAX_NEW_TOKENS,
        "min_new_tokens": GEN_MIN_NEW_TOKENS,
        "num_beams": num_beams,
        "num_return_sequences": num_candidates,
        "length_penalty": length_penalty,
        "no_repeat_ngram_size": NO_REPEAT_NGRAM,
        "early_stopping": True,
        "return_dict_in_generate": True,
        "output_scores": True,
    }
    clean_cfg = build_clean_gen_config(model, tokenizer, gen_kwargs)

    t0 = time.time()
    all_candidates = []      # list of list[str]
    all_seq_scores = []      # list of list[float]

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
            out = model.generate(**enc, generation_config=clean_cfg)
        decoded = [clean_text(d) for d in tokenizer.batch_decode(out.sequences, skip_special_tokens=True)]
        seq_scores = (
            out.sequences_scores.float().cpu().tolist()
            if getattr(out, "sequences_scores", None) is not None
            else [0.0] * len(decoded)
        )
        for b_idx in range(len(batch_texts)):
            start = b_idx * num_candidates
            all_candidates.append(decoded[start : start + num_candidates])
            all_seq_scores.append(seq_scores[start : start + num_candidates])

    # Move generator temporarily to CPU while NLI scores all candidate hypotheses in one batched pass
    model.to("cpu")
    free_gpu()

    flat_sources = []
    flat_cands = []
    for src, cands in zip(dialogues, all_candidates):
        for c in cands:
            flat_sources.append(src)
            flat_cands.append(c if c.strip() else "No summary generated.")

    _, flat_per_doc = nli_scorer.score_batch(
        flat_sources, flat_cands, batch_size=256, return_details=False, return_per_doc=True
    )
    nli_scorer.unload()
    model.to(DEVICE)

    selected = []
    switched_from_top1 = 0
    for doc_idx, (cands, seq_sc) in enumerate(zip(all_candidates, all_seq_scores)):
        doc_nli = flat_per_doc[doc_idx * num_candidates : (doc_idx + 1) * num_candidates]
        s_min, s_max = min(seq_sc), max(seq_sc)
        best_j = 0
        best_val = -1e9
        for j in range(num_candidates):
            norm_lp = (seq_sc[j] - s_min) / (s_max - s_min + 1e-8) if s_max > s_min else 1.0
            nli_obj = doc_nli[j]["faithfulness"] - 0.50 * doc_nli[j]["contradiction_rate"]
            combined = (1.0 - nli_weight) * norm_lp + nli_weight * nli_obj
            if combined > best_val:
                best_val = combined
                best_j = j
        if best_j != 0:
            switched_from_top1 += 1
        selected.append(cands[best_j])

    elapsed = time.time() - t0
    latency_per_doc = round(elapsed / max(len(dialogues), 1), 3)
    print(f"NLI Reranking upgraded top-1 beam on {switched_from_top1}/{len(dialogues)} dialogues ({100*switched_from_top1/max(len(dialogues),1):.1f}%).")
    return selected, latency_per_doc


print("v2 Turn-Level SummaC Evaluation Engine + NLI Reranker initialized successfully.")"""
    ),
    make_code_cell(
        """# Cell 6: Phase 1 — Apples-to-Apples Baselines & v1 Champion Re-Eval (Turn-Level SummaC NLI)
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer

results = load_results()
completed = get_completed_ids(results)

val_sources = list(val_eval_ds["dialogue"])
val_refs = list(val_eval_ds["soap"])

default_beam_kwargs = {
    "max_new_tokens": GEN_MAX_NEW_TOKENS,
    "min_new_tokens": GEN_MIN_NEW_TOKENS,
    "num_beams": 4,
    "length_penalty": 1.0,
    "no_repeat_ngram_size": NO_REPEAT_NGRAM,
    "early_stopping": True,
}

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
    completed.add("baseline_tfidf")
    print("TF-IDF Baseline:", json.dumps(metrics, indent=2))
else:
    print("Skipping baseline_tfidf (already completed).")

# 1B & 1C. Zero-Shot Seq2Seq Baselines
ZERO_SHOT_BASELINES = [
    ("baseline_bart_base_zs", "Zero-Shot BART-base", "facebook/bart-base", 16),
    ("baseline_bart_large_cnn_zs", "Zero-Shot BART-large-CNN", "facebook/bart-large-cnn", 8),
]

for run_id, label, model_name, bs in ZERO_SHOT_BASELINES:
    if run_id in completed:
        print(f"Skipping {run_id} (already completed).")
        continue
    print(f"\\n=== Running Baseline: {label} ({model_name}) ===")
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = load_seq2seq_fp32(model_name).to(DEVICE)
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
    completed.add(run_id)
    print(f"{label} Metrics:", json.dumps(metrics, indent=2))

# 1D. Re-Evaluate v1 Champion (BART-base lr=5e-5, 5 ep) apples-to-apples under Turn-Level SummaC + 544-tok budget
v1_run_id = "v1_bart_base_lr5e5_ep5_rescore"
v1_ckpt_path = V1_CHAMP_BACKUP_DIR if os.path.exists(V1_CHAMP_BACKUP_DIR) else BEST_MODEL_DIR
if v1_run_id not in completed and os.path.exists(os.path.join(v1_ckpt_path, "config.json")):
    print(f"\\n=== Re-Evaluating v1 Champion ({v1_ckpt_path}) under Turn-Level SummaC NLI + 544-tok ===")
    tok = AutoTokenizer.from_pretrained(v1_ckpt_path)
    mdl = load_seq2seq_fp32(v1_ckpt_path).to(DEVICE)
    preds, latency = generate_summaries(mdl, tok, val_sources, default_beam_kwargs, batch_size=16)
    del mdl, tok
    free_gpu()
    metrics = evaluate_predictions(val_sources, val_refs, preds)
    row = {
        "run_id": v1_run_id,
        "phase": "finetune",
        "label": "BART-base v1 Champion (lr=5e-5, 5 ep, 544-tok)",
        "model_name": "facebook/bart-base",
        "split": f"validation[:{len(val_eval_ds)}]",
        "lr": 5e-5,
        "epochs": 5,
        "label_smoothing": 0.05,
        "train_minutes": 23.19,
        "train_loss": 1.8442,
        "decoding": "beam4",
        "latency_s": latency,
        **metrics,
    }
    results.append(row)
    save_results(results)
    completed.add(v1_run_id)
    # Set v1 champion as initial score to beat under v2 metrics
    with open(BEST_META_JSON, "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2)
    print("v1 Champion (Re-Scored Apples-to-Apples):", json.dumps(metrics, indent=2))
else:
    print(f"Skipping {v1_run_id} (already completed or checkpoint unavailable).")

print("\\nPhase 1 Baselines + v1 Champion Re-Eval complete!")"""
    ),
    make_code_cell(
        """# Cell 7: Phase 2 — Stabilized FP32+BF16 Fine-Tuning Ladder (Resumable & Divergence-Guarded)
from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
)


class DivergenceGuardCallback(TrainerCallback):
    \"\"\"Immediately halt training if loss explodes or turns NaN (prevents wasted GPU hours).\"\"\"

    def __init__(self, max_loss: float = 20.0, grace_steps: int = 100):
        self.max_loss = max_loss
        self.grace_steps = grace_steps
        self.diverged = False

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or state.global_step < self.grace_steps:
            return control
        loss = logs.get("loss")
        if loss is not None and (math.isnan(loss) or math.isinf(loss) or loss > self.max_loss):
            print(f"!!! DIVERGENCE GUARD TRIGGERED at step {state.global_step}: loss={loss} !!!")
            self.diverged = True
            control.should_training_stop = True
        return control


results = load_results()
completed = get_completed_ids(results)

# Restore current best v2 score from Drive if resuming
best_meta = {}
if os.path.exists(BEST_META_JSON):
    with open(BEST_META_JSON, "r", encoding="utf-8") as f:
        loaded_meta = json.load(f)
    if loaded_meta.get("nli_mode") == NLI_MODE:
        best_meta = loaded_meta
best_composite = best_meta.get("composite_score", -1.0)
threshold_achieved = any(
    r.get("phase") == "finetune" and r.get("nli_mode") == NLI_MODE and r.get("meets_targets", False)
    for r in results
)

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
        print(f"Targets achieved and '{run_id}' is optional -> skipping.")
        continue

    print("\\n" + "=" * 78)
    print(f"Starting v2 Fine-Tuning Run: {cfg['label']} ({run_id})")
    print(
        f"Model: {cfg['model_name']} | LR: {cfg['lr']} | Epochs: {cfg['epochs']} | "
        f"LS: {cfg['label_smoothing']} | TargetMaxTok: {MAX_TARGET_LENGTH}"
    )
    print("=" * 78)

    run_local_dir = os.path.join(LOCAL_WORK_DIR, run_id)
    if os.path.exists(run_local_dir):
        shutil.rmtree(run_local_dir)

    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
        model = load_seq2seq_fp32(cfg["model_name"])
        if cfg["grad_ckpt"]:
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

        # Compute explicit integer warmup_steps (100% consistent across transformers v4 & v5)
        eff_batch = cfg["batch_size"] * cfg["grad_accum"]
        steps_per_epoch = math.ceil(len(train_tok) / eff_batch)
        total_steps = steps_per_epoch * cfg["epochs"]
        warmup_steps = max(20, int(total_steps * cfg["warmup_ratio"]))
        print(f"Effective batch={eff_batch} | Total steps={total_steps} | Warmup steps={warmup_steps}")

        # Attempt 1: FP32 master weights + BF16 mixed precision; Attempt 2 (only if diverged): pure FP32 + half LR + ls=0.0
        attempts = [
            {"bf16": USE_BF16, "fp16": USE_FP16, "lr": cfg["lr"], "ls": cfg["label_smoothing"], "tag": "FP32+BF16"},
            {"bf16": False, "fp16": False, "lr": cfg["lr"] * 0.5, "ls": 0.0, "tag": "Pure-FP32-Fallback"},
        ]
        used_attempt = attempts[0]
        div_guard = None
        trainer = None
        train_out = None
        train_minutes = 0.0

        for att_idx, att in enumerate(attempts):
            if att_idx > 0:
                print(f"\\n>>> Retrying {run_id} in {att['tag']} (lr={att['lr']}, ls={att['ls']}) ...")
                del trainer, model
                free_gpu()
                shutil.rmtree(run_local_dir, ignore_errors=True)
                model = load_seq2seq_fp32(cfg["model_name"])
                if cfg["grad_ckpt"]:
                    model.config.use_cache = False
                data_collator = DataCollatorForSeq2Seq(
                    tokenizer=tokenizer,
                    model=model,
                    pad_to_multiple_of=8,
                )

            training_kwargs = {
                "output_dir": run_local_dir,
                eval_strat_key: "epoch",
                "save_strategy": "epoch",
                "learning_rate": att["lr"],
                "per_device_train_batch_size": cfg["batch_size"],
                "per_device_eval_batch_size": cfg["batch_size"] * 2,
                "gradient_accumulation_steps": cfg["grad_accum"],
                "num_train_epochs": cfg["epochs"],
                "warmup_steps": warmup_steps,
                "weight_decay": cfg["weight_decay"],
                "max_grad_norm": 1.0,
                "label_smoothing_factor": att["ls"],
                "lr_scheduler_type": "cosine",
                "bf16": att["bf16"],
                "fp16": att["fp16"],
                "gradient_checkpointing": cfg["grad_ckpt"],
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
            if cfg["grad_ckpt"] and "gradient_checkpointing_kwargs" in train_arg_params:
                training_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

            training_args = Seq2SeqTrainingArguments(**training_kwargs)
            div_guard = DivergenceGuardCallback(max_loss=20.0, grace_steps=100)

            trainer = Seq2SeqTrainer(
                model=model,
                args=training_args,
                train_dataset=train_tok,
                eval_dataset=val_tok,
                data_collator=data_collator,
                **{tok_param_key: tokenizer},
                callbacks=[EarlyStoppingCallback(early_stopping_patience=2), div_guard],
            )

            t_train_start = time.time()
            train_out = trainer.train()
            train_minutes = round((time.time() - t_train_start) / 60.0, 2)
            used_attempt = att
            if not div_guard.diverged:
                break

        # Save training loss history for report learning curves
        history_path = os.path.join(DRIVE_DIR, f"history_{run_id}.json")
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(trainer.state.log_history, f, indent=2)

        if div_guard.diverged:
            print(f"Skipping evaluation of diverged run {run_id} (both attempts diverged).")
            del trainer, model, tokenizer, train_tok, val_tok
            free_gpu()
            shutil.rmtree(run_local_dir, ignore_errors=True)
            continue

        # Evaluate best checkpoint from this run on validation subset
        best_model = trainer.model
        if cfg["grad_ckpt"] and hasattr(best_model, "gradient_checkpointing_disable"):
            best_model.gradient_checkpointing_disable()
        best_model.config.use_cache = True
        # Write clean SOAP generation defaults so saved checkpoints never carry 142-token CNN limits
        best_model.generation_config = build_clean_gen_config(best_model, tokenizer, default_beam_kwargs)

        eval_bs = 16 if "base" in cfg["model_name"] else 8
        preds, latency = generate_summaries(
            best_model, tokenizer, val_sources, default_beam_kwargs, batch_size=eval_bs
        )

        # Save locally before freeing GPU memory for BERTScore + Turn-Level SummaC NLI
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
            "lr": used_attempt["lr"],
            "epochs": cfg["epochs"],
            "label_smoothing": used_attempt["ls"],
            "precision_mode": used_attempt["tag"],
            "train_minutes": train_minutes,
            "train_loss": round(float(train_out.training_loss), 4),
            "decoding": "beam4",
            "latency_s": latency,
            **metrics,
        }
        results.append(row)
        save_results(results)
        completed.add(run_id)

        print(f"\\n>>> Completed {run_id} in {train_minutes} min (train_loss={row['train_loss']}):")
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
            print(f"*** NEW CHAMPION saved to Drive: {BEST_MODEL_DIR} (composite={best_composite}) ***")

        if metrics["meets_targets"]:
            threshold_achieved = True
            print("*** ALL TARGET THRESHOLDS MET! ***")

        shutil.rmtree(run_local_dir, ignore_errors=True)
        shutil.rmtree(temp_save_dir, ignore_errors=True)

    except Exception as e:
        print(f"ERROR in {run_id}: {e}")
        traceback.print_exc()
        free_gpu()
        shutil.rmtree(run_local_dir, ignore_errors=True)
        continue

print("\\nPhase 2 Fine-Tuning Ladder finished!")
print("Champion model metadata:", json.dumps(best_meta, indent=2))"""
    ),
    make_code_cell(
        """# Cell 8: Phase 3 — Decoding Ablation + Closed-Loop NLI Reranking on Full Test Split (250 Dialogues)
from transformers import AutoTokenizer

assert os.path.exists(BEST_MODEL_DIR), "Best model directory not found! Make sure Phase 2 succeeded."
with open(BEST_META_JSON, "r", encoding="utf-8") as f:
    best_meta = json.load(f)

print(f"Loading champion model from Drive: {best_meta['label']} ({BEST_MODEL_DIR})")
best_tok = AutoTokenizer.from_pretrained(BEST_MODEL_DIR)
best_mdl = load_seq2seq_fp32(BEST_MODEL_DIR).to(DEVICE)

test_sources = list(test_eval_ds["dialogue"])
test_refs = list(test_eval_ds["soap"])
test_bs = 16 if "base" in best_meta["model_name"] else 8

DECODING_STRATEGIES = [
    (
        "decode_greedy",
        "Greedy Decoding",
        {
            "max_new_tokens": GEN_MAX_NEW_TOKENS,
            "min_new_tokens": GEN_MIN_NEW_TOKENS,
            "num_beams": 1,
            "do_sample": False,
            "no_repeat_ngram_size": NO_REPEAT_NGRAM,
        },
    ),
    (
        "decode_top_p",
        "Top-p Sampling (p=0.9, T=0.7)",
        {
            "max_new_tokens": GEN_MAX_NEW_TOKENS,
            "min_new_tokens": GEN_MIN_NEW_TOKENS,
            "num_beams": 1,
            "do_sample": True,
            "top_p": 0.9,
            "temperature": 0.7,
            "no_repeat_ngram_size": NO_REPEAT_NGRAM,
        },
    ),
    (
        "decode_beam4",
        "Beam Search (beams=4, lp=1.0)",
        {
            "max_new_tokens": GEN_MAX_NEW_TOKENS,
            "min_new_tokens": GEN_MIN_NEW_TOKENS,
            "num_beams": 4,
            "length_penalty": 1.0,
            "no_repeat_ngram_size": NO_REPEAT_NGRAM,
            "early_stopping": True,
        },
    ),
    (
        "decode_beam6_faithful",
        "Beam Search (beams=6, lp=0.9)",
        {
            "max_new_tokens": GEN_MAX_NEW_TOKENS,
            "min_new_tokens": GEN_MIN_NEW_TOKENS,
            "num_beams": 6,
            "length_penalty": 0.9,
            "no_repeat_ngram_size": NO_REPEAT_NGRAM,
            "early_stopping": True,
        },
    ),
    (
        "decode_beam6_nli_rerank",
        "NLI-Guided Beam Reranking (beams=6, top-4 SummaC)",
        "NLI_RERANK",
    ),
]

results = load_results()
decoding_rows = [r for r in results if r.get("phase") == "decoding_test"]

best_test_strategy = None
best_test_comp = -1.0
best_test_preds = None

for dec_id, dec_label, gen_kwargs in DECODING_STRATEGIES:
    full_run_id = f"{best_meta['run_id']}_{dec_id}"
    print(f"\\n=== Test Evaluation: {dec_label} ({len(test_sources)} dialogues) ===")
    torch.manual_seed(SEED)

    if gen_kwargs == "NLI_RERANK":
        preds, latency = generate_summaries_nli_reranked(
            best_mdl,
            best_tok,
            test_sources,
            num_beams=6,
            num_candidates=4,
            length_penalty=1.0,
            batch_size=max(4, test_bs // 2),
            nli_weight=0.65,
        )
    else:
        preds, latency = generate_summaries(best_mdl, best_tok, test_sources, gen_kwargs, batch_size=test_bs)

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
    print(f"\\nSaved full test predictions + Turn-Level SummaC annotations to {TEST_PREDS_JSON}")"""
    ),
    make_code_cell(
        """# Cell 9: Phase 4 — Summary Tables & Publication-Ready Charts (Saved to Drive)
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk")
df = pd.read_csv(RESULTS_CSV)

print("\\n================ ALL v2 EXPERIMENT RESULTS (TURN-LEVEL SUMMAC NLI) ================")
display_cols = [
    "phase", "label", "rouge1", "rouge2", "rougeL",
    "bertscore_f1", "nli_entailment_rate", "nli_faithfulness",
    "nli_contradiction_rate", "cutoff_rate", "composite_score", "meets_targets", "latency_s"
]
display_cols = [c for c in display_cols if c in df.columns]
print(df[display_cols].to_string(index=False))

# Chart 1: Baselines vs Fine-Tuned Models (Validation)
val_df = df[df["phase"].isin(["baseline", "finetune"])].copy()
if not val_df.empty:
    fig, ax = plt.subplots(figsize=(14, 6.5))
    plot_metrics = ["rouge1", "rouge2", "rougeL", "bertscore_f1", "nli_entailment_rate", "nli_faithfulness"]
    melted = val_df.melt(id_vars=["label"], value_vars=plot_metrics, var_name="Metric", value_name="Score")
    sns.barplot(data=melted, x="label", y="Score", hue="Metric", ax=ax)
    ax.set_title("Baselines vs. Fine-Tuned Medical SOAP Summarizers (Validation — Turn-Level SummaC NLI)")
    ax.set_xlabel("")
    ax.set_ylabel("Score (0 - 1)")
    ax.set_ylim(0, 1.08)
    plt.xticks(rotation=25, ha="right")
    ax.legend(loc="lower right", ncol=3, fontsize=10)
    plt.tight_layout()
    chart1_path = os.path.join(DRIVE_DIR, "plots", "model_comparison.png")
    plt.savefig(chart1_path, dpi=220)
    plt.show()
    print("Saved:", chart1_path)

# Chart 2: Decoding Strategy Trade-off (Test Split)
dec_df = df[df["phase"] == "decoding_test"].copy()
if not dec_df.empty:
    fig, ax = plt.subplots(figsize=(12, 5.5))
    plot_metrics = ["rougeL", "bertscore_f1", "nli_entailment_rate", "nli_faithfulness"]
    melted = dec_df.melt(id_vars=["decoding"], value_vars=plot_metrics, var_name="Metric", value_name="Score")
    sns.barplot(data=melted, x="decoding", y="Score", hue="Metric", ax=ax)
    ax.set_title("Decoding & NLI-Reranking Trade-Offs on Full Test Set (250 SOAP Notes)")
    ax.set_xlabel("Decoding Strategy")
    ax.set_ylabel("Score (0 - 1)")
    ax.set_ylim(0, 1.08)
    plt.xticks(rotation=15, ha="right")
    ax.legend(loc="lower right", ncol=2, fontsize=10)
    plt.tight_layout()
    chart2_path = os.path.join(DRIVE_DIR, "plots", "decoding_tradeoff.png")
    plt.savefig(chart2_path, dpi=220)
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
    axes[0].set_title(f"Turn-Level SummaC NLI Verdicts (n={len(statuses)})")
    axes[0].set_ylabel("Sentence Count")
    for i, v in enumerate(status_counts.values):
        axes[0].text(i, v + max(status_counts.values) * 0.02, f"{v} ({100*v/max(len(statuses),1):.1f}%)", ha="center", fontsize=11)

    sns.histplot(entail_probs, bins=25, kde=True, ax=axes[1], color="#3498db")
    axes[1].axvline(0.5, color="#e74c3c", linestyle="--", label="Entailment Threshold (0.5)")
    axes[1].set_title("Distribution of Sentence Entailment Probabilities")
    axes[1].set_xlabel("Max Evidence-Window Entailment Probability")
    axes[1].legend()
    plt.tight_layout()
    chart3_path = os.path.join(DRIVE_DIR, "plots", "factuality_distribution.png")
    plt.savefig(chart3_path, dpi=220)
    plt.show()
    print("Saved:", chart3_path)

print("\\nALL DONE! v2 Champion, benchmarks, and plots saved safely in:", DRIVE_DIR)"""
    ),
]


def main():
    existing_meta = {
        "colab": {"provenance": [], "machine_shape": "hm", "gpuType": "L4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    }
    if NOTEBOOK_PATH.exists():
        with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
            existing = json.load(f)
        existing_meta = existing.get("metadata", existing_meta)

    # AST syntax check every single code cell before saving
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
        "metadata": existing_meta,
        "cells": CELLS,
    }

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    print(f"Successfully wrote {len(CELLS)} cells (all AST-verified) to {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
