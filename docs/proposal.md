# Project Proposal: Domain-Specific Clinical SOAP Note Summarization with Sliding-Window NLI Factuality Scoring

**Course Checkpoint:** Week 6 Project Proposal  
**Domain:** Medical / Clinical Natural Language Processing  
**System Name:** MedVerify SOAP

---

## 1. Problem Scope & Clinical Motivation

Physicians spend up to two hours on Electronic Health Record (EHR) documentation for every hour of direct patient care, making clinical note-taking one of the primary drivers of clinician burnout. Automated abstractive summarization of doctor–patient consultations into structured **SOAP notes** (*Subjective, Objective, Assessment, Plan*) offers substantial workflow relief. However, general-purpose sequence-to-sequence Transformers frequently produce **clinical hallucinations**—such as flipping symptom laterality (*right eye* → *left eye*), fabricating medication allergies, omitting negative findings (*denies chest pain*), or altering dosages. In clinical settings, even a single hallucinated sentence can lead to misdiagnosis or unsafe prescribing.

Furthermore, standard summarization metrics such as **ROUGE** measure surface n-gram overlap and routinely fail to penalize fluent but factually contradicted statements. This project addresses both gaps by building **MedVerify SOAP**, an end-to-end NLP pipeline that:
1. Fine-tunes domain-adapted lightweight sequence-to-sequence Transformers (**BART-base** and biomedical-pretrained **BioBART-base**) on clinical doctor–patient consultations.
2. Pairs generation with a **Sliding-Window Natural Language Inference (NLI) Factuality Scorer** (`FacebookAI/roberta-large-mnli`) that verifies every generated SOAP sentence against overlapping chunks of the source dialogue.
3. Deploys the dual-model pipeline in an interactive **Streamlit + FastAPI** web application with color-coded sentence-level verification (green for supported facts, amber for unverified claims, red for potential hallucinations) and source evidence inspection.

---

## 2. Dataset Details

We use the publicly available **`omi-health/medical-dialogue-to-soap-summary`** benchmark dataset from Hugging Face, comprising **10,000** multi-turn doctor–patient consultations paired with structured clinical SOAP notes:

| Split | Examples | Mean / P95 Dialogue Length | Mean / P95 SOAP Note Length | Context Window Fit (1,024 tok) |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 9,250 | 414.9 / 494.0 words | 246.4 / 312.0 words | >99% fit without truncation |
| **Validation** | 500 | 415.1 / 492.0 words | 246.2 / 312.0 words | >99% fit without truncation |
| **Test** | 250 | 418.1 / 496.5 words | 246.3 / 315.6 words | >99% fit without truncation |

Unlike long-document biomedical corpora such as raw PubMed papers (3,000+ words), clinical dialogues fit cleanly within the 1,024-token encoder window of BART/BioBART. This minimizes input truncation and ensures that downstream NLI hallucination flags reflect genuine generation errors rather than truncated context.

---

## 3. Baseline Setup & Experimental Plan

### 3.1 Baselines
To quantify the gains of domain-specific fine-tuning, we evaluate three baselines on the same validation subset:
- **Extractive TF-IDF Baseline:** Non-neural sentence ranker selecting top-scoring dialogue utterances.
- **Zero-Shot `facebook/bart-base`:** Un-tuned sequence-to-sequence Transformer baseline.
- **Zero-Shot `facebook/bart-large-cnn`:** Out-of-the-box news summarization model demonstrating domain mismatch on clinical dialogues.

### 3.2 Domain Fine-Tuning & Ablations
Training is executed on an NVIDIA L4 GPU (24 GB VRAM, BF16 mixed precision) using an automated, resumable experiment ladder:
- **Backbone Comparison:** General-domain `facebook/bart-base` vs. biomedical-pretrained `GanjinZero/biobart-base` (with automatic escalation to `bart-large` / `biobart-large` if target thresholds are not met).
- **Hyperparameter Tuning:** Systematic comparison across learning rates (`3e-5` vs. `5e-5`), epoch budgets (3–6 epochs with early stopping), and label smoothing (`0.0`, `0.05`, `0.10`) under a cosine learning-rate schedule.
- **Decoding Strategy Evaluation (Full 250-Example Test Split):** Greedy decoding vs. Top-p sampling (`p=0.9, T=0.7`) vs. Beam Search (`beams=4, lp=1.0`) vs. Faithful Beam Search (`beams=6, lp=0.85`).

### 3.3 Evaluation Metrics & Target Thresholds
Each model is evaluated across three complementary dimensions:
- **Surface Overlap:** ROUGE-1, ROUGE-2, and ROUGE-L (F1, stemmed).
- **Semantic Similarity:** BERTScore Precision, Recall, and F1 (`roberta-large`).
- **Factual Fidelity (Sliding-Window NLI):** Source dialogues are segmented into overlapping 280-word windows (stride 140) to avoid RoBERTa's 512-token limit. Each summary sentence $s_i$ is scored across all chunks $c_k$ to compute:
  - *Direct Entailment Rate:* fraction of sentences with $\max_k P_{\text{entail}}(c_k, s_i) \ge 0.50$.
  - *NLI Faithfulness:* mean of $\frac{P_e}{P_e + P_c + \epsilon}$ across sentences.
  - *Contradiction Rate:* fraction of sentences where $P_e < 0.50$ and $P_c \ge 0.40$.

**Target Success Thresholds:** ROUGE-L $\ge 0.42$, BERTScore F1 $\ge 0.89$, NLI Faithfulness $\ge 85\%$, and Direct Entailment Rate $\ge 70\%$.

---

## 4. Deployment & Deliverables Timeline

- **Weeks 6–7:** Finalize proposal, data preprocessing pipeline, and baseline benchmarks.
- **Weeks 8–9:** Execute Colab GPU fine-tuning ladder, decoding ablations, and sentence-level error analysis.
- **Weeks 10–11:** Deploy interactive Streamlit web application (`@st.cache_resource`) + FastAPI REST backend featuring side-by-side SOAP verification, evidence window inspection, and a live Hallucination Stress Test.
- **Week 12:** Complete 10–15 page IEEE/APA final report and record the <5-minute demonstration video.

---

## 5. References

1. M. Lewis et al., "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension," in *Proc. ACL*, 2020, pp. 7871–7880.
2. H. Yuan et al., "BioBART: Pretraining and Evaluation of a Biomedical Generative Language Model," in *Proc. BioNLP Workshop (ACL)*, 2022, pp. 97–109.
3. Y. Liu et al., "RoBERTa: A Robustly Optimized BERT Pretraining Approach," *arXiv:1907.11692*, 2019.
4. P. Laban, T. Schnabel, P. N. Bennett, and M. A. Hearst, "SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization," *Trans. ACL*, vol. 10, pp. 163–177, 2022.
5. T. Zhang, V. Kishore, F. Wu, K. Q. Weinberger, and Y. Artzi, "BERTScore: Evaluating Text Generation with BERT," in *Proc. ICLR*, 2020.
6. C.-Y. Lin, "ROUGE: A Package for Automatic Evaluation of Summaries," in *Proc. ACL Text Summarization Branches Out*, 2004, pp. 74–81.
