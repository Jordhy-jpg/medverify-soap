"""Interactive Streamlit Web Application for Medical SOAP Note Summarization
and Sentence-Level NLI Factuality Verification.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import (
    BEST_META_PATH,
    BEST_MODEL_DIR,
    COLAB_PLOTS_DIR,
    DECODING_CSV_PATH,
    EXPERIMENTS_CSV_PATH,
    GEN_MAX_NEW_TOKENS,
    GEN_MIN_NEW_TOKENS,
    SAMPLE_DIALOGUES_PATH,
    TARGETS,
    TEST_PREDS_PATH,
    get_available_nli_models,
    get_available_summarizer_models,
    has_finetuned_checkpoint,
)
from src.factuality import FactualityReport, NLIFactualityScorer, SentenceVerdict
from src.metrics import compute_bertscore, compute_rouge
from src.preprocessing import parse_dialogue_turns, parse_soap_sections
from src.summarizer import load_summarizer

# ---------------------------------------------------------------------------
# Page Config & Custom Clinical Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MedVerify SOAP — Clinical Summarizer & Factuality Scorer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #134e4a 100%);
        color: #f8fafc;
        padding: 1.35rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(45, 212, 191, 0.25);
    }
    .hero-banner h1 { margin: 0 0 0.3rem 0; font-size: 1.75rem; font-weight: 700; color: #ffffff; }
    .hero-banner p { margin: 0; font-size: 0.96rem; color: #cbd5e1; }
    .turn-box {
        padding: 0.65rem 0.9rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        font-size: 0.92rem;
        line-height: 1.5;
    }
    .turn-doctor {
        background-color: #f0f9ff;
        border-left: 4px solid #0284c7;
        color: #0f172a;
    }
    .turn-patient {
        background-color: #f8fafc;
        border-left: 4px solid #64748b;
        color: #1e293b;
    }
    .turn-speaker {
        font-weight: 700;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.15rem;
        display: block;
    }
    .soap-section-hdr {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #0f766e;
        margin-top: 0.9rem;
        margin-bottom: 0.35rem;
        border-bottom: 1px solid #cbd5e1;
        padding-bottom: 0.15rem;
    }
    .verdict-supported {
        background-color: #dcfce7;
        border-left: 4px solid #16a34a;
        color: #14532d;
        padding: 0.55rem 0.8rem;
        border-radius: 6px;
        margin-bottom: 0.45rem;
        font-size: 0.93rem;
        line-height: 1.5;
    }
    .verdict-unverified {
        background-color: #fef9c3;
        border-left: 4px solid #ca8a04;
        color: #713f12;
        padding: 0.55rem 0.8rem;
        border-radius: 6px;
        margin-bottom: 0.45rem;
        font-size: 0.93rem;
        line-height: 1.5;
    }
    .verdict-contradicted {
        background-color: #fee2e2;
        border-left: 4px solid #dc2626;
        color: #7f1d1d;
        padding: 0.55rem 0.8rem;
        border-radius: 6px;
        margin-bottom: 0.45rem;
        font-size: 0.93rem;
        line-height: 1.5;
    }
    .badge {
        display: inline-block;
        padding: 0.12rem 0.45rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        margin-left: 0.45rem;
        vertical-align: middle;
    }
    .badge-supported { background: #16a34a; color: #ffffff; }
    .badge-unverified { background: #ca8a04; color: #ffffff; }
    .badge-contradicted { background: #dc2626; color: #ffffff; }
    .legend-bar {
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
        font-size: 0.84rem;
        margin-bottom: 0.75rem;
        color: #334155;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Resources (@st.cache_resource for fast interactive inference)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading summarizer weights...")
def get_cached_summarizer(model_name_or_path: str):
    return load_summarizer(model_name_or_path)


@st.cache_resource(show_spinner="Loading NLI factuality classifier...")
def get_cached_nli_scorer(nli_model_name: str):
    return NLIFactualityScorer(model_name=nli_model_name)


@st.cache_data
def load_sample_dialogues() -> List[Dict[str, Any]]:
    if SAMPLE_DIALOGUES_PATH.exists():
        return json.loads(SAMPLE_DIALOGUES_PATH.read_text(encoding="utf-8"))
    return []


# ---------------------------------------------------------------------------
# Rendering Helpers
# ---------------------------------------------------------------------------
def render_dialogue_panel(dialogue: str) -> None:
    turns = parse_dialogue_turns(dialogue)
    if not turns:
        st.info("No source dialogue provided.")
        return
    html_parts = []
    for t in turns:
        css_cls = "turn-doctor" if t["role"] == "doctor" else "turn-patient"
        speaker = html.escape(t["speaker"])
        text = html.escape(t["text"])
        html_parts.append(
            f'<div class="turn-box {css_cls}">'
            f'<span class="turn-speaker">{speaker}</span>{text}</div>'
        )
    st.markdown("".join(html_parts), unsafe_allow_html=True)


def render_verified_soap(report: FactualityReport) -> None:
    st.markdown(
        '<div class="legend-bar">'
        '<span><span class="badge badge-supported">SUPPORTED</span> Entailed by source (P &ge; 0.50)</span>'
        '<span><span class="badge badge-unverified">UNVERIFIED</span> Insufficient evidence</span>'
        '<span><span class="badge badge-contradicted">HALLUCINATION</span> Contradicts source (P &ge; 0.40)</span>'
        "</div>",
        unsafe_allow_html=True,
    )

    if not report.sentences:
        st.warning("No sentences found to verify.")
        return

    grouped: Dict[str, List[SentenceVerdict]] = {}
    for verdict in report.sentences:
        grouped.setdefault(verdict.section, []).append(verdict)

    section_order = ["Subjective", "Objective", "Assessment", "Plan", "General"]
    ordered_keys = [k for k in section_order if k in grouped] + [
        k for k in grouped if k not in section_order
    ]

    for sec in ordered_keys:
        st.markdown(f'<div class="soap-section-hdr">{html.escape(sec)}</div>', unsafe_allow_html=True)
        for v in grouped[sec]:
            css_cls = f"verdict-{v.status}"
            badge_cls = f"badge-{v.status}"
            label = (
                "SUPPORTED"
                if v.status == "supported"
                else ("HALLUCINATION" if v.status == "contradicted" else "UNVERIFIED")
            )
            conf_pct = f"{v.faithfulness * 100:.0f}%"
            sent_html = html.escape(v.sentence)
            st.markdown(
                f'<div class="{css_cls}">'
                f"{sent_html}"
                f'<span class="badge {badge_cls}">{label} &middot; {conf_pct}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )


def render_kpi_dashboard(
    report: FactualityReport,
    rouge_scores: Optional[Dict[str, float]] = None,
    bert_scores: Optional[Dict[str, float]] = None,
    gen_latency: Optional[float] = None,
) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Factual Confidence (NLI)",
        f"{report.faithfulness_score * 100:.1f}%",
        delta=f"{(report.faithfulness_score - TARGETS['nli_faithfulness']) * 100:+.1f}% vs target",
    )
    c2.metric(
        "Direct Entailment Rate",
        f"{report.entailment_rate * 100:.1f}%",
        delta=f"{report.supported_count}/{report.total_sentences} sentences",
    )
    c3.metric(
        "Potential Hallucinations",
        f"{report.contradiction_rate * 100:.1f}%",
        delta=f"{report.contradicted_count} flagged",
        delta_color="inverse",
    )
    total_lat = (gen_latency or 0.0) + report.latency_s
    c4.metric(
        "Pipeline Latency",
        f"{total_lat:.2f}s",
        delta=f"NLI: {report.latency_s:.2f}s",
    )

    if rouge_scores or bert_scores:
        st.markdown("##### Reference Comparison Metrics")
        cols = st.columns(6 if bert_scores else 3)
        if rouge_scores:
            cols[0].metric("ROUGE-1", f"{rouge_scores['rouge1']:.4f}")
            cols[1].metric("ROUGE-2", f"{rouge_scores['rouge2']:.4f}")
            cols[2].metric(
                "ROUGE-L",
                f"{rouge_scores['rougeL']:.4f}",
                delta=f"{rouge_scores['rougeL'] - TARGETS['rougeL']:+.4f} vs target",
            )
        if bert_scores:
            cols[3].metric("BERTScore P", f"{bert_scores['bertscore_p']:.4f}")
            cols[4].metric("BERTScore R", f"{bert_scores['bertscore_r']:.4f}")
            cols[5].metric(
                "BERTScore F1",
                f"{bert_scores['bertscore_f1']:.4f}",
                delta=f"{bert_scores['bertscore_f1'] - TARGETS['bertscore_f1']:+.4f} vs target",
            )


def render_evidence_audit(report: FactualityReport) -> None:
    with st.expander("Sentence-Level NLI Evidence Audit & Probabilities", expanded=False):
        rows = [
            {
                "Section": v.section,
                "Status": v.status.upper(),
                "Faithfulness": f"{v.faithfulness * 100:.1f}%",
                "P(Entail)": v.entail_prob,
                "P(Neutral)": v.neutral_prob,
                "P(Contradict)": v.contra_prob,
                "Sentence": v.sentence,
            }
            for v in report.sentences
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.markdown("**Inspect Source Evidence Window per Sentence:**")
        for idx, v in enumerate(report.sentences, start=1):
            icon = "✅" if v.status == "supported" else ("🚨" if v.status == "contradicted" else "⚠️")
            with st.expander(f"{icon} [{v.section}] Sentence {idx}: {v.sentence[:95]}..."):
                st.write(f"**Verdict:** `{v.status.upper()}` | **P(Entail):** `{v.entail_prob}` | **P(Contradict):** `{v.contra_prob}` | **Faithfulness:** `{v.faithfulness:.4f}`")
                st.caption(f"Matched Source Dialogue Window (Chunk #{v.best_chunk_id}):")
                st.code(v.best_evidence_chunk, language=None)


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
st.sidebar.title("Pipeline Controls")

if has_finetuned_checkpoint():
    meta_txt = ""
    if BEST_META_PATH.exists():
        meta = json.loads(BEST_META_PATH.read_text(encoding="utf-8"))
        meta_txt = f" ({meta.get('label', 'Champion')})"
    st.sidebar.success(f"Colab Fine-Tuned Weights Loaded{meta_txt}")
else:
    st.sidebar.info(
        "Colab checkpoint not found locally. Using HF / baseline models. "
        "Download `best_model/` from [Google Drive](https://drive.google.com/drive/folders/1Zg4i-N917264E7sDTJffAn91rBGSo0nE) "
        "into `artifacts_from_colab/best_model/`."
    )

summarizer_map = get_available_summarizer_models()
selected_summ_label = st.sidebar.selectbox("Summarizer Model", list(summarizer_map.keys()))
selected_summ_id = summarizer_map[selected_summ_label]

nli_map = get_available_nli_models()
selected_nli_label = st.sidebar.selectbox("NLI Factuality Classifier", list(nli_map.keys()))
selected_nli_id = nli_map[selected_nli_label]

st.sidebar.markdown("---")
st.sidebar.subheader("Decoding Settings")
decoding_choice = st.sidebar.radio(
    "Decoding Strategy",
    options=["beam_search", "beam_nli_rerank", "greedy", "top_p"],
    format_func=lambda x: {
        "beam_search": "Beam Search",
        "beam_nli_rerank": "NLI-Guided Beam Reranking (Closed-Loop)",
        "greedy": "Greedy Decoding",
        "top_p": "Top-p Sampling",
    }[x],
)
max_new_tokens = st.sidebar.slider("Max Summary Tokens", 128, 600, GEN_MAX_NEW_TOKENS, step=16)
min_new_tokens = st.sidebar.slider("Min Summary Tokens", 32, 160, GEN_MIN_NEW_TOKENS, step=8)

num_beams = 4
length_penalty = 1.0
top_p = 0.9
temperature = 0.7

if decoding_choice in {"beam_search", "beam_nli_rerank"}:
    default_beams = 6 if decoding_choice == "beam_nli_rerank" else 4
    num_beams = st.sidebar.slider("Beam Width", 2, 8, default_beams)
    length_penalty = st.sidebar.slider("Length Penalty", 0.6, 1.4, 1.0, step=0.05)
elif decoding_choice == "top_p":
    top_p = st.sidebar.slider("Top-p (Nucleus)", 0.5, 0.98, 0.9, step=0.02)
    temperature = st.sidebar.slider("Temperature", 0.2, 1.3, 0.7, step=0.05)

no_repeat_ngram = st.sidebar.slider("No-Repeat N-gram Size", 0, 5, 4)

st.sidebar.markdown("---")
compute_bs_flag = st.sidebar.checkbox(
    "Compute BERTScore (when reference given)",
    value=False,
    help="BERTScore (roberta-large) is accurate but takes ~10-20s on CPU.",
)


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>🩺 MedVerify SOAP — Clinical Dialogue Summarizer &amp; Factuality Scorer</h1>
        <p>Fine-tuned Seq2Seq Clinical SOAP Note Generation paired with Sliding-Window RoBERTa-MNLI Sentence-Level Hallucination Detection</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_stress, tab_bench = st.tabs(
    [
        "1. Live Summarizer & Factuality Dashboard",
        "2. Hallucination Stress Test",
        "3. Colab Benchmarks & Error Analysis",
    ]
)

samples = load_sample_dialogues()

# ---------------------------------------------------------------------------
# Tab 1: Live Summarizer & Factuality Dashboard
# ---------------------------------------------------------------------------
with tab_live:
    sample_options = ["Custom Input (Paste Dialogue)"] + [s["title"] for s in samples]
    chosen_sample = st.selectbox("Load Sample Clinical Consultation (from HF Test Split)", sample_options)

    default_dialogue = ""
    default_reference = ""
    if chosen_sample != "Custom Input (Paste Dialogue)":
        matched = next(s for s in samples if s["title"] == chosen_sample)
        default_dialogue = matched["dialogue"]
        default_reference = matched["reference_soap"]

    dialogue_input = st.text_area(
        "Doctor–Patient Consultation Transcript",
        value=default_dialogue,
        height=220,
        placeholder="Doctor: What brings you in today?\nPatient: I've had chest pain for two days...",
    )

    with st.expander("Optional: Reference SOAP Note (enables live ROUGE & BERTScore)", expanded=False):
        reference_input = st.text_area(
            "Reference Clinical SOAP Note",
            value=default_reference,
            height=160,
        )

    run_btn = st.button("Generate SOAP Note & Verify Factuality", type="primary", width="stretch")

    if run_btn:
        if not dialogue_input.strip():
            st.error("Please paste a clinical dialogue or pick a sample consultation first.")
        else:
            summarizer = get_cached_summarizer(selected_summ_id)
            nli_scorer = get_cached_nli_scorer(selected_nli_id)

            if decoding_choice == "beam_nli_rerank" and hasattr(
                summarizer, "summarize_with_nli_rerank"
            ):
                with st.spinner("Generating top-4 beams & reranking with Turn-Level SummaC NLI..."):
                    gen_res, fact_report = summarizer.summarize_with_nli_rerank(
                        dialogue=dialogue_input,
                        nli_scorer=nli_scorer,
                        max_new_tokens=max_new_tokens,
                        min_new_tokens=min_new_tokens,
                        num_beams=max(6, num_beams),
                        num_candidates=4,
                        length_penalty=length_penalty,
                        no_repeat_ngram_size=no_repeat_ngram,
                    )
            else:
                with st.spinner("Generating clinical SOAP summary..."):
                    gen_res = summarizer.summarize(
                        dialogue=dialogue_input,
                        decoding_strategy=decoding_choice,
                        max_new_tokens=max_new_tokens,
                        min_new_tokens=min_new_tokens,
                        num_beams=num_beams,
                        length_penalty=length_penalty,
                        top_p=top_p,
                        temperature=temperature,
                        no_repeat_ngram_size=no_repeat_ngram,
                    )

                with st.spinner("Scoring sentence-level NLI factuality across evidence windows..."):
                    fact_report = nli_scorer.score_summary(dialogue_input, gen_res.summary)

            rouge_res = None
            bert_res = None
            if reference_input.strip():
                rouge_res = compute_rouge(gen_res.summary, reference_input)
                if compute_bs_flag:
                    with st.spinner("Computing BERTScore (roberta-large)..."):
                        bert_res = compute_bertscore(gen_res.summary, reference_input)

            st.session_state["last_dialogue"] = dialogue_input
            st.session_state["last_gen"] = gen_res
            st.session_state["last_fact"] = fact_report
            st.session_state["last_rouge"] = rouge_res
            st.session_state["last_bert"] = bert_res

    if "last_fact" in st.session_state:
        gen_res = st.session_state["last_gen"]
        fact_report = st.session_state["last_fact"]
        rouge_res = st.session_state["last_rouge"]
        bert_res = st.session_state["last_bert"]

        st.markdown("---")
        render_kpi_dashboard(
            fact_report,
            rouge_scores=rouge_res,
            bert_scores=bert_res,
            gen_latency=gen_res.latency_s,
        )

        if gen_res.input_stats.get("was_truncated"):
            st.warning(
                f"Input dialogue ({gen_res.input_stats['token_count']} tokens) exceeded the "
                f"{gen_res.input_stats['max_length']}-token encoder window and was truncated."
            )

        left_col, right_col = st.columns([1, 1], gap="large")
        with left_col:
            st.subheader("Source Clinical Dialogue")
            st.caption(
                f"{gen_res.input_stats['word_count']} words · "
                f"{gen_res.input_stats['turn_count']} turns · "
                f"~{gen_res.input_stats['token_count']} tokens"
            )
            render_dialogue_panel(st.session_state["last_dialogue"])

        with right_col:
            st.subheader("Verified SOAP Summary")
            st.caption(
                f"Model: `{gen_res.model_name}` · Strategy: `{gen_res.decoding_strategy}` · "
                f"{gen_res.summary_word_count} words"
            )
            render_verified_soap(fact_report)

        render_evidence_audit(fact_report)


# ---------------------------------------------------------------------------
# Tab 2: Interactive Hallucination Stress Test (Ideal for Live Demo)
# ---------------------------------------------------------------------------
with tab_stress:
    st.subheader("Interactive Hallucination Detection Stress Test")
    st.markdown(
        "Edit any sentence below—for example, **flip a symptom's laterality** (*right eye → left eye*), "
        "**change a medication dosage**, or **invent an allergy**—and re-verify to see the NLI scorer "
        "catch the contradiction in real time."
    )

    stress_source = st.text_area(
        "Source Clinical Dialogue",
        value=st.session_state.get(
            "last_dialogue",
            samples[0]["dialogue"] if samples else "",
        ),
        height=170,
        key="stress_source_box",
    )
    stress_summary = st.text_area(
        "Editable Candidate SOAP Summary",
        value=(
            st.session_state["last_gen"].summary
            if "last_gen" in st.session_state
            else (samples[0]["reference_soap"] if samples else "")
        ),
        height=190,
        key="stress_summary_box",
    )

    if st.button("Verify Candidate Summary", type="primary"):
        if not stress_source.strip() or not stress_summary.strip():
            st.error("Both source dialogue and candidate summary are required.")
        else:
            nli_scorer = get_cached_nli_scorer(selected_nli_id)
            with st.spinner("Running sliding-window NLI verification..."):
                stress_report = nli_scorer.score_summary(stress_source, stress_summary)
            render_kpi_dashboard(stress_report)
            render_verified_soap(stress_report)
            render_evidence_audit(stress_report)


# ---------------------------------------------------------------------------
# Tab 3: Colab Experiment Benchmarks & Error Analysis
# ---------------------------------------------------------------------------
with tab_bench:
    st.subheader("Colab Experiment Benchmarks & Hallucination Analysis")

    if not EXPERIMENTS_CSV_PATH.exists():
        st.info(
            "No Colab benchmark CSV found in `artifacts_from_colab/`. "
            "Download the Colab artifacts from [Google Drive](https://drive.google.com/drive/folders/1Zg4i-N917264E7sDTJffAn91rBGSo0nE) "
            "into `artifacts_from_colab/` and refresh this page to inspect all benchmark tables, "
            "interactive plots, and test predictions."
        )
    else:
        exp_df = pd.read_csv(EXPERIMENTS_CSV_PATH)
        st.markdown("#### 1. Baselines vs. Fine-Tuned Models (Validation)")
        val_df = exp_df[exp_df["phase"].isin(["baseline", "finetune"])].copy()
        if not val_df.empty:
            cols_show = [
                c
                for c in [
                    "phase",
                    "label",
                    "rouge1",
                    "rouge2",
                    "rougeL",
                    "bertscore_f1",
                    "nli_entailment_rate",
                    "nli_faithfulness",
                    "nli_contradiction_rate",
                    "composite_score",
                    "meets_targets",
                ]
                if c in val_df.columns
            ]
            st.dataframe(val_df[cols_show], width="stretch", hide_index=True)

            melted = val_df.melt(
                id_vars=["label"],
                value_vars=["rouge1", "rouge2", "rougeL", "bertscore_f1", "nli_faithfulness"],
                var_name="Metric",
                value_name="Score",
            )
            fig = px.bar(
                melted,
                x="label",
                y="Score",
                color="Metric",
                barmode="group",
                range_y=[0, 1.05],
                title="Model Performance Across Surface, Semantic, and NLI Factuality Metrics",
            )
            st.plotly_chart(fig, width="stretch")

        if DECODING_CSV_PATH.exists():
            st.markdown("#### 2. Decoding Strategy Comparison (Full 250-Example Test Split)")
            dec_df = pd.read_csv(DECODING_CSV_PATH)
            st.dataframe(dec_df, width="stretch", hide_index=True)

        if COLAB_PLOTS_DIR.exists():
            imgs = sorted(COLAB_PLOTS_DIR.glob("*.png"))
            if imgs:
                st.markdown("#### 3. Saved Colab Figures")
                p_cols = st.columns(min(len(imgs), 3))
                for i, img_path in enumerate(imgs):
                    p_cols[i % len(p_cols)].image(str(img_path), caption=img_path.name, width="stretch")

        if TEST_PREDS_PATH.exists():
            st.markdown("#### 4. Test-Set Prediction & Hallucination Browser")
            bundle = json.loads(TEST_PREDS_PATH.read_text(encoding="utf-8"))
            preds = bundle.get("predictions", [])
            if preds:
                only_flagged = st.checkbox("Show only test cases with at least 1 flagged hallucination")
                filtered = [
                    p
                    for p in preds
                    if (not only_flagged)
                    or any(s["status"] == "contradicted" for s in p.get("sentence_factuality", []))
                ]
                st.caption(f"Showing {len(filtered)} / {len(preds)} test examples")
                if filtered:
                    pick_idx = st.slider("Select Test Case", 0, len(filtered) - 1, 0)
                    item = filtered[pick_idx]
                    c_a, c_b = st.columns(2)
                    with c_a:
                        st.markdown("**Source Dialogue**")
                        render_dialogue_panel(item["dialogue"])
                    with c_b:
                        st.markdown("**Generated SOAP Note (Annotated)**")
                        for s in item.get("sentence_factuality", []):
                            st_cls = f"verdict-{s['status']}"
                            st.markdown(
                                f'<div class="{st_cls}">{html.escape(s["sentence"])} '
                                f'<span class="badge badge-{s["status"]}">{s["status"].upper()} '
                                f'{s["faithfulness"]*100:.0f}%</span></div>',
                                unsafe_allow_html=True,
                            )
