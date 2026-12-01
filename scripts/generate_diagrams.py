"""Generate high-DPI architecture and sliding-window NLI diagrams for the written report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIGURES_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#f0f9ff", edgecolor="#0284c7", title_color="#0f172a"):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=8.5, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=title_color)


def draw_arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color="#475569", lw=1.6),
    )
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.025, label, ha="center", va="bottom", fontsize=8.2, color="#334155")


def build_system_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.95,
        "MedVerify SOAP: End-to-End Clinical Summarization & Factuality Scoring Architecture",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
    )

    # Layer 1: Input & Preprocessing
    draw_box(
        ax, 0.03, 0.56, 0.21, 0.25,
        "1. Input & Preprocessing",
        "Doctor-Patient Dialogue\nText Cleaning + Turn Parsing\nHF BPE Tokenizer (1024 tok)",
        facecolor="#f8fafc", edgecolor="#475569",
    )

    # Layer 2A: Summarizer
    draw_box(
        ax, 0.31, 0.66, 0.26, 0.21,
        "2A. Fine-Tuned Summarizer",
        "BART-base / BioBART-base\nTrained on 9,250 SOAP Notes\nBeam Search / Greedy / Top-p",
        facecolor="#ecfeff", edgecolor="#0f766e", title_color="#134e4a",
    )

    # Layer 2B: Factuality Scorer
    draw_box(
        ax, 0.31, 0.30, 0.26, 0.24,
        "2B. Sliding-Window NLI",
        "RoBERTa-large-MNLI\n280-word chunks (stride 140)\nSentence-Level Entailment &\nContradiction Aggregation",
        facecolor="#fefce8", edgecolor="#ca8a04", title_color="#713f12",
    )

    # Layer 2C: Reference Metrics
    draw_box(
        ax, 0.31, 0.06, 0.26, 0.17,
        "2C. Reference Evaluator",
        "ROUGE-1 / ROUGE-2 / ROUGE-L\nBERTScore (P / R / F1)",
        facecolor="#f5f3ff", edgecolor="#7c3aed", title_color="#4c1d95",
    )

    # Layer 3: Deployment UI & API
    draw_box(
        ax, 0.66, 0.34, 0.31, 0.46,
        "3. Interactive Deployment Layer",
        "Streamlit Web App (@st.cache_resource)\n+ FastAPI REST Service\n\n• Side-by-Side Dialogue & SOAP Note\n• Green / Amber / Red Factuality Badges\n• Evidence Window Audit & Stress Test\n• Colab Benchmark Comparison Tab",
        facecolor="#f0fdf4", edgecolor="#16a34a", title_color="#14532d",
    )

    # Arrows
    draw_arrow(ax, 0.24, 0.72, 0.31, 0.76, "Tokens")
    draw_arrow(ax, 0.24, 0.61, 0.31, 0.44, "Source Chunks")
    draw_arrow(ax, 0.44, 0.66, 0.44, 0.54, "SOAP Sentences")
    draw_arrow(ax, 0.57, 0.76, 0.66, 0.68, "SOAP Note")
    draw_arrow(ax, 0.57, 0.42, 0.66, 0.52, "Verdicts & Evidence")
    draw_arrow(ax, 0.57, 0.14, 0.66, 0.39, "Optional Ref Metrics")

    out = FIGURES_DIR / "system_architecture.png"
    plt.tight_layout()
    plt.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def build_sliding_window_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.93,
        "SummaC-Style Granular NLI Verification (Turn & Q&A Pair Evidence Windows)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
    )

    # Source chunks
    draw_box(ax, 0.04, 0.64, 0.25, 0.16, "Evidence Window 0", "Single Turn (Doctor / Patient)", facecolor="#e0f2fe", edgecolor="#0284c7")
    draw_box(ax, 0.04, 0.42, 0.25, 0.16, "Evidence Window 1", "Adjacent Q&A Pair (Turn t + t+1)", facecolor="#e0f2fe", edgecolor="#0284c7")
    draw_box(ax, 0.04, 0.20, 0.25, 0.16, "Evidence Window k", "Overlapping Turn / Sentence Window", facecolor="#e0f2fe", edgecolor="#0284c7")

    # Summary sentence
    draw_box(
        ax, 0.36, 0.42, 0.26, 0.22,
        "RoBERTa-large-MNLI",
        "Scores (Window_k, Sentence_i)\n-> (P_entail, P_neutral, P_contra)",
        facecolor="#fef9c3", edgecolor="#ca8a04", title_color="#713f12",
    )

    # Aggregation
    draw_box(
        ax, 0.69, 0.32, 0.28, 0.42,
        "Max-Evidence Aggregation",
        "P_e = max_k P_entail(k)\nIf P_e >= 0.50: P_c from best_entail\nElse: P_c = max_k P_contra(k)\nFaithfulness = P_e / (P_e + P_c)\n\nGreen: Supported (P_e >= 0.50)\nRed: Hallucination (P_c >= 0.40)\nAmber: Unverified / Neutral",
        facecolor="#dcfce7", edgecolor="#16a34a", title_color="#14532d",
    )

    draw_arrow(ax, 0.29, 0.72, 0.36, 0.57)
    draw_arrow(ax, 0.29, 0.50, 0.36, 0.53)
    draw_arrow(ax, 0.29, 0.28, 0.36, 0.48)
    draw_arrow(ax, 0.62, 0.53, 0.69, 0.53)

    out = FIGURES_DIR / "sliding_window_nli.png"
    plt.tight_layout()
    plt.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = build_system_architecture()
    p2 = build_sliding_window_diagram()
    print("Generated figures:", p1, p2)
