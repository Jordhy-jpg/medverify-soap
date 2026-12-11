"""Central configuration for the Medical SOAP Summarizer & Factuality Scoring project."""

from pathlib import Path
from typing import Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DIALOGUES_PATH = DATA_DIR / "sample_dialogues.json"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts_from_colab"
BEST_MODEL_DIR = ARTIFACTS_DIR / "best_model"
BEST_META_PATH = ARTIFACTS_DIR / "best_model_meta.json"
EXPERIMENTS_CSV_PATH = ARTIFACTS_DIR / "experiments_summary.csv"
DECODING_CSV_PATH = ARTIFACTS_DIR / "decoding_comparison.csv"
TEST_PREDS_PATH = ARTIFACTS_DIR / "test_predictions_best.json"
DATASET_STATS_PATH = ARTIFACTS_DIR / "dataset_stats.json"
COLAB_PLOTS_DIR = ARTIFACTS_DIR / "plots"
DOCS_DIR = PROJECT_ROOT / "docs"
FIGURES_DIR = DOCS_DIR / "figures"

DATASET_NAME = "omi-health/medical-dialogue-to-soap-summary"
MAX_INPUT_LENGTH = 1024
MAX_TARGET_LENGTH = 576
GEN_MAX_NEW_TOKENS = 544
GEN_MIN_NEW_TOKENS = 80

DEFAULT_NLI_MODEL = "FacebookAI/roberta-large-mnli"
FAST_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
DEFAULT_BERTSCORE_MODEL = "roberta-large"

TARGETS: Dict[str, float] = {
    "rougeL": 0.42,
    "bertscore_f1": 0.89,
    "nli_faithfulness": 0.85,
    "nli_entailment_rate": 0.70,
}

DECODING_PRESETS: Dict[str, Dict[str, Any]] = {
    "beam_search": {
        "label": "Beam Search (Balanced)",
        "num_beams": 4,
        "do_sample": False,
        "length_penalty": 1.0,
        "no_repeat_ngram_size": 4,
        "early_stopping": True,
    },
    "beam_faithful": {
        "label": "Beam Search (Faithful, beams=6)",
        "num_beams": 6,
        "do_sample": False,
        "length_penalty": 0.9,
        "no_repeat_ngram_size": 4,
        "early_stopping": True,
    },
    "beam_nli_rerank": {
        "label": "NLI-Guided Beam Reranking (Closed-Loop)",
        "num_beams": 6,
        "num_candidates": 4,
        "do_sample": False,
        "length_penalty": 1.0,
        "no_repeat_ngram_size": 4,
        "early_stopping": True,
    },
    "greedy": {
        "label": "Greedy Decoding",
        "num_beams": 1,
        "do_sample": False,
        "no_repeat_ngram_size": 4,
    },
    "top_p": {
        "label": "Top-p Sampling",
        "num_beams": 1,
        "do_sample": True,
        "top_p": 0.9,
        "temperature": 0.7,
        "no_repeat_ngram_size": 4,
    },
}


def has_finetuned_checkpoint() -> bool:
    """Return True if a fine-tuned model checkpoint has been synced from Colab/Drive."""
    return BEST_MODEL_DIR.exists() and (BEST_MODEL_DIR / "config.json").exists()


def get_champion_display_name() -> str:
    """Return a clear display label for the local fine-tuned checkpoint."""
    import json

    label = "Fine-Tuned Champion"
    meta_model = ""
    if BEST_META_PATH.exists():
        try:
            meta = json.loads(BEST_META_PATH.read_text(encoding="utf-8"))
            raw_label = str(meta.get("label", "")).strip()
            meta_model = str(meta.get("model_name", "")).lower()
            if raw_label:
                short = raw_label.split("(")[0].strip()
                label = f"{short} (Fine-Tuned Champion)"
        except Exception:
            pass

    # Cross-check checkpoint architecture (large=1024 vs base=768) in case git metadata is newer than local weights
    cfg_path = BEST_MODEL_DIR / "config.json"
    if cfg_path.exists() and meta_model:
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            d_model = int(cfg.get("d_model", 0))
            if "large" in meta_model and d_model == 768:
                label = "BART-base v1 (Local weights outdated — re-download best_model/ from Google Drive)"
        except Exception:
            pass
    return label


def get_available_summarizer_models() -> Dict[str, str]:
    """Return mapping of human-friendly display label -> model identifier or local path."""
    models: Dict[str, str] = {}
    if has_finetuned_checkpoint():
        models[get_champion_display_name()] = str(BEST_MODEL_DIR)
    models["BioBART-base (Zero-Shot / Biomedical Pretrained)"] = "GanjinZero/biobart-base"
    models["BART-base (Zero-Shot Baseline)"] = "facebook/bart-base"
    models["BART-large-CNN (Zero-Shot News Baseline)"] = "facebook/bart-large-cnn"
    models["Extractive TF-IDF (Non-Neural Baseline)"] = "tfidf-extractive"
    return models


def get_available_nli_models() -> Dict[str, str]:
    """Return mapping of NLI display label -> HuggingFace model identifier."""
    return {
        "RoBERTa-large-MNLI (Paper Default, Highest Accuracy)": DEFAULT_NLI_MODEL,
        "DeBERTa-v3-small-NLI (Fast CPU Inference)": FAST_NLI_MODEL,
    }
