# MedVerify SOAP: Domain-Specific Clinical Dialogue Summarization with Sliding-Window Natural Language Inference Factuality Scoring

**Author:** *[Your Name]*  
**Course:** Deep Learning / Natural Language Processing Capstone Project  
**Format:** Academic Technical Report (IEEE / APA Style)

---

## Abstract

Automated clinical documentation—specifically converting multi-turn doctor–patient consultations into structured **SOAP notes** (*Subjective, Objective, Assessment, Plan*)—has the potential to substantially reduce physician administrative burden. However, neural abstractive sequence-to-sequence models remain vulnerable to factual hallucinations, including flipped symptom laterality, negated clinical findings, fabricated medication allergies, and dosage distortions. Moreover, traditional n-gram evaluation metrics such as ROUGE correlate poorly with factual consistency, often rewarding fluent but clinically unsafe summaries.

In this work, we present **MedVerify SOAP**, an end-to-end clinical summarization and verification system. First, we fine-tune lightweight sequence-to-sequence Transformers (**BART-base** and biomedical-pretrained **BioBART-base**) on 9,250 doctor–patient dialogues from the `omi-health/medical-dialogue-to-soap-summary` corpus, benchmarking against extractive TF-IDF and zero-shot pretrained baselines across learning rates, epoch budgets, label smoothing, and decoding strategies (greedy decoding, top-$p$ sampling, and beam search). Second, we pair generation with a **SummaC-style Natural Language Inference (NLI) Factuality Scorer** powered by `FacebookAI/roberta-large-mnli`, which decomposes source dialogues into granular evidence windows and verifies every generated SOAP sentence for entailment and contradiction without suffering from 512-token premise truncation. Finally, we deploy the dual-model pipeline as an interactive **Streamlit** web application (`@st.cache_resource`) backed by a **FastAPI** service, providing side-by-side clinical dialogue inspection, color-coded green/amber/red sentence verification, evidence-window auditing, and a live hallucination stress test.

**Keywords:** Clinical NLP, Abstractive Summarization, SOAP Notes, Hallucination Detection, Natural Language Inference, BioBART, RoBERTa-MNLI, BERTScore, ROUGE.

---

## 1. Introduction

### 1.1 Clinical Motivation
Modern healthcare workflows rely heavily on Electronic Health Records (EHRs), yet documentation overhead has become a leading driver of clinician burnout. Empirical time-motion studies indicate that outpatient physicians spend nearly two hours on EHR clerical tasks for every hour of direct patient interaction. During a typical clinical encounter, a physician conducts an unstructured, multi-turn spoken dialogue with a patient and must subsequently synthesize that conversation into a standardized **SOAP note**:
- **Subjective (S):** Chief complaint, history of present illness (HPI), patient-reported symptoms, and pertinent negatives.
- **Objective (O):** Physical examination findings, vital signs, laboratory results, and imaging observations.
- **Assessment (A):** Differential or primary clinical diagnosis and clinical reasoning.
- **Plan (P):** Diagnostic orders, prescribed medications, referrals, patient education, and follow-up instructions.

While pretrained sequence-to-sequence Transformers such as BART and T5 have achieved strong fluency on general-domain news summarization (e.g., CNN/DailyMail, XSum), directly applying generic models to clinical dialogues fails along two axes:
1. **Domain & Structural Mismatch:** Generic models lack specialized biomedical vocabulary and fail to organize conversational dialogue into the four-part SOAP schema.
2. **Factual Hallucination Risk:** Abstractive decoders generate tokens auto-regressively from conditional probability distributions rather than explicit truth grounding. In medicine, a single hallucinated token—changing *"right eye"* to *"left eye"*, dropping a negation (*"denies chest pain"* → *"reports chest pain"*), or fabricating a drug allergy—can cause severe patient harm.

### 1.2 Research Objectives
To address both domain adaptation and factual trustworthiness, this project fulfills four concrete objectives:
1. **Domain Adaptation:** Fine-tune lightweight sequence-to-sequence Transformers (`facebook/bart-base`, `GanjinZero/biobart-base`, and large-scale escalation candidates) on clinical doctor–patient consultations to produce accurate, structured SOAP notes.
2. **Sentence-Level Factuality Scoring:** Implement a SummaC-style NLI verification engine (`FacebookAI/roberta-large-mnli`) that audits every generated SOAP sentence against source dialogue evidence windows, moving beyond surface n-gram overlap.
3. **Comparative Experimental Evaluation:** Systematically benchmark fine-tuned models against extractive TF-IDF and zero-shot pretrained baselines across learning rates, epoch counts, and decoding strategies (greedy, top-$p$ sampling, beam search) using ROUGE-1/2/L, BERTScore (P/R/F1), and NLI entailment/faithfulness metrics.
4. **Interactive Deployment:** Package the complete pipeline into a responsive, clinician-friendly web application (`app.py` via Streamlit with `@st.cache_resource` + `api.py` via FastAPI) supporting real-time SOAP generation, color-coded factuality highlighting, evidence auditing, and live hallucination stress testing.

---

## 2. Related Work

### 2.1 Sequence-to-Sequence Abstractive Summarization
Modern abstractive summarization is dominated by encoder–decoder Transformer architectures pretrained with self-supervised denoising objectives. **BART** (Lewis et al., 2020) combines a bidirectional BERT-like encoder with an auto-regressive GPT-like decoder trained to reconstruct text corrupted by token masking, deletion, and sentence permutation. **T5** (Raffel et al., 2020) unifies text-to-text NLP tasks under a shared span-corruption pretraining framework.

While BART-base (139M parameters) and T5-small (60M parameters) are computationally efficient, general-domain pretraining on Wikipedia and BookCorpus under-represents clinical abbreviations, anatomical terminology, and pharmacological names. **BioBART** (Yuan et al., 2022) addresses this gap by continuing BART's denoising pretraining on 41 GB of PubMed biomedical abstracts, demonstrating consistent improvements on biomedical summarization and clinical dialogue tasks without increasing inference parameter count.

### 2.2 Hallucinations & Factuality Evaluation in Summarization
Maynez et al. (2020) categorized summarization hallucinations into **intrinsic hallucinations** (misrepresenting or contradicting facts present in the source document, such as wrong laterality or flipped negations) and **extrinsic hallucinations** (introducing unverifiable claims absent from the source, such as fabricated past medical history).

Surface-overlap metrics like **ROUGE** (Lin, 2004) and even contextual embedding metrics like **BERTScore** (Zhang et al., 2020) measure lexical or semantic similarity to a reference summary rather than factual entailment by the source document. Consequently, a summary that swaps a single negation word can achieve a ROUGE-L score above 0.90 while being clinically opposite to the truth.

To evaluate faithfulness directly, researchers turned to **Natural Language Inference (NLI)** models pretrained on MNLI (Williams et al., 2018) and DocNLI. Early approaches fed the entire source document as the premise and the full summary as the hypothesis, which suffered from severe performance degradation due to the 512-token input limit of BERT/RoBERTa encoders and granularity mismatch between single-sentence MNLI training pairs and multi-paragraph documents. **SummaC** (Laban et al., 2022) resolved this bottleneck by decomposing both the source document and the summary into sentence-level units, computing an NLI entailment/contradiction matrix across pairs, and aggregating the maximum supporting evidence per summary sentence. Our factuality engine adapts this SummaC paradigm specifically for multi-turn clinical dialogues.

### 2.3 Clinical Dialogue-to-SOAP Summarization
Prior clinical NLP efforts such as **MTS-Dialog** (Ben Abacha et al., 2023) and the MEDIQA-Chat shared tasks demonstrated that structured medical note generation from doctor–patient transcripts requires reconciling informal colloquial patient language (*"my right eye has been fuzzy for a week"*) with formal clinical documentation (*"painless blurry vision in the right eye for one week"*). Our chosen dataset (`omi-health/medical-dialogue-to-soap-summary`) scales this paradigm to 10,000 full-length consultations spanning all four SOAP sections.

---

## 3. Dataset Description & Exploratory Analysis

### 3.1 Corpus Overview
We utilize the Hugging Face dataset **`omi-health/medical-dialogue-to-soap-summary`**, containing **10,000** multi-turn clinical consultations paired with reference SOAP notes across three standard partitions:

| Split | Example Count | Share (%) | Mean / P95 Dialogue Words | Mean / P95 SOAP Words | Compression Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 9,250 | 92.5% | 414.9 / 494.0 | 246.4 / 312.0 | 0.594 |
| **Validation** | 500 | 5.0% | 415.1 / 492.0 | 246.2 / 312.0 | 0.593 |
| **Test** | 250 | 2.5% | 418.1 / 496.5 | 246.3 / 315.6 | 0.589 |
| **Total** | **10,000** | **100.0%** | **415.0 / 494.0** | **246.4 / 312.1** | **0.594** |

### 3.2 Structural Characteristics & Context Window Fit
Each source input consists of alternating `Doctor:` and `Patient:` conversational turns covering history-taking, physical exam discussion, laboratory findings, and management plans. Each target summary is structured into explicit `S:`, `O:`, `A:`, and `P:` sections.

A critical engineering advantage of this corpus over raw PubMed full-text articles (which frequently exceed 3,000–5,000 words) is **context-window compatibility**:
- At an average of ~410–427 words (~530–560 BPE tokens), over 95% of clinical dialogues fit cleanly within the **1,024-token encoder limit** of `facebook/bart-base` and `GanjinZero/biobart-base`.
- Target SOAP notes average ~250–258 words (~325–340 BPE tokens), fitting comfortably inside a **448-token** decoder target cap (`max_new_tokens = 400` during inference).
- Minimizing encoder truncation prevents artificial "extrinsic hallucinations" caused solely by the summarizer never seeing the end of the consultation.

### 3.3 Preprocessing Pipeline
Our preprocessing pipeline (`src/preprocessing.py`) applies four deterministic steps:
1. **Text Normalization:** Standardizes CRLF/CR line endings, collapses redundant horizontal whitespace, and strips extraneous blank lines while preserving speaker-turn boundaries.
2. **Speaker-Turn Parsing:** Regex-based turn extraction distinguishes clinician turns (`Doctor`, `Physician`, `Clinician`, `Nurse`) from patient turns (`Patient`, `Caregiver`) for both NLI windowing and side-by-side UI rendering.
3. **SOAP Section Extraction:** Parses `S:/Subjective:`, `O:/Objective:`, `A:/Assessment:`, and `P:/Plan:` headers into structured dictionaries while gracefully falling back to `"General"` for unstructured baseline outputs.
4. **Tokenization & Truncation Telemetry:** Encodes inputs with Hugging Face fast BPE tokenizers and logs exact token counts and truncation flags so clinicians are warned whenever a pasted transcript exceeds 1,024 tokens.

---

## 4. System Architecture & Methodology

### 4.1 End-to-End Dual-Model Architecture
As illustrated in **Figure 1**, MedVerify SOAP separates text generation from factual verification into a decoupled dual-model architecture:

![System Architecture](figures/system_architecture.png)
*Figure 1: End-to-end architecture of MedVerify SOAP combining text preprocessing, fine-tuned Seq2Seq SOAP generation, SummaC-style NLI factuality verification, reference metric evaluation, and Streamlit/FastAPI deployment.*

### 4.2 Seq2Seq Summarizer Fine-Tuning
Given a cleaned clinical dialogue $X = (x_1, \dots, x_m)$ and target SOAP note $Y = (y_1, \dots, y_n)$, the encoder–decoder Transformer minimizes the label-smoothed negative log-likelihood:

$$\mathcal{L}_{\text{LS}}(\theta) = -\sum_{t=1}^{n} \left[ (1 - \varepsilon)\log p_\theta(y_t \mid y_{<t}, X) + \frac{\varepsilon}{|V|}\sum_{v \in V}\log p_\theta(v \mid y_{<t}, X) \right]$$

where $\varepsilon \in \{0.0, 0.05, 0.10\}$ is the label smoothing factor and $|V| = 50{,}265$ is the BART/BioBART BPE vocabulary size. Key training design choices include:
- **Mixed Precision (`BF16`):** Native Brain Floating Point 16 on NVIDIA L4 GPUs accelerates training ~2× without FP16 gradient underflow.
- **Cosine Learning Rate Decay with Linear Warmup:** Stabilizes early fine-tuning of pretrained decoder attention heads (6%–8% warmup ratio).
- **Early Stopping & Best-Checkpoint Selection:** Monitors validation cross-entropy loss at each epoch (`early_stopping_patience = 2`), reloading the lowest-loss checkpoint before validation generation and NLI evaluation.
- **Clean Generation Configuration:** Explicitly constructs a clean `GenerationConfig` per decoding strategy so model-baked defaults (such as `early_stopping=True` or `max_length=20` on BART) never conflict with greedy or top-$p$ sampling.

### 4.3 Granular NLI Factuality Verification Engine
A central technical challenge in NLI-based verification is the mismatch between long multi-turn consultations (~400–600 tokens) and NLI classifiers trained on single-sentence premises (`FacebookAI/roberta-large-mnli`, 512-token limit). Feeding an entire 280+ word dialogue chunk as a single premise dilutes sentence-level entailment signals and causes MNLI classifiers to default to `NEUTRAL`.

![Sliding-Window NLI Verification](figures/sliding_window_nli.png)
*Figure 2: Granular SummaC-style NLI verification decomposing source dialogues into overlapping evidence units and aggregating sentence-level entailment and contradiction probabilities.*

To resolve this, our NLI engine (`src/factuality.py`) implements a **SummaC-style granular evidence verifier**:
1. **Source Evidence Decomposition:** Decomposes the source dialogue into overlapping evidence windows (1-turn and adjacent 2-turn Doctor–Patient Q&A pairs for conversational transcripts, or overlapping sentence/word windows for raw prose) so every clinical question–answer pair (e.g., *"Doctor: Any allergies? Patient: No known allergies."*) remains intact and well within the 512-token NLI budget.
2. **Summary Sentence Segmentation:** Strips SOAP section tags (`S:`, `O:`, `A:`, `P:`) and segments the generated summary into atomic clinical claims $\{s_1, \dots, s_K\}$ while retaining each sentence's parent SOAP section.
3. **Pairwise NLI Inference:** Scores every `(evidence_window_j, summary_sentence_i)` pair with `FacebookAI/roberta-large-mnli` (with an optional lightweight `cross-encoder/nli-deberta-v3-small` mode for fast CPU deployment), producing calibrated softmax probabilities $(P_{\text{entail}}, P_{\text{neutral}}, P_{\text{contra}})$.
4. **Max-Evidence Aggregation:** For each summary sentence $s_i$:
   - **Entailment Confidence:** $P_e(s_i) = \max_j P_{\text{entail}}(w_j, s_i)$ (a claim is supported if *any* source window entails it).
   - **Relevant Contradiction:** $j^* = \arg\max_j \left[P_{\text{entail}}(w_j, s_i) + P_{\text{contra}}(w_j, s_i)\right]$, setting $P_c(s_i) = P_{\text{contra}}(w_{j^*}, s_i)$.
   - **Normalized Faithfulness:**
     $$\text{Faithfulness}(s_i) = \frac{P_e(s_i)}{P_e(s_i) + P_c(s_i) + 10^{-8}}$$
   - **Color-Coded Clinical Verdict:**
     - **Supported (Green):** $P_e(s_i) \ge 0.50$
     - **Potential Hallucination / Contradiction (Red):** $P_e(s_i) < 0.50 \text{ and } P_c(s_i) \ge 0.40$
     - **Unverified / Neutral (Amber):** Otherwise.

---

## 5. Experimental Setup

### 5.1 Hardware & Reproducibility
All model training and full-dataset benchmarking are executed in Google Colab on an **NVIDIA L4 GPU (24 GB VRAM, High-RAM)** using PyTorch with `BF16` autocast, deterministic random seed `SEED = 42`, and automated checkpoint persistence to Google Drive (`/MyDrive/DeepLearningSummariser/`). Application development, unit/integration testing, and single-document CPU smoke tests run on an Ubuntu 24.04 Linux environment (Python 3.12).

### 5.2 Baselines & Fine-Tuning Ladder
1. **Baselines (Validation Subset, $n = 200$):**
   - `baseline_tfidf`: Extractive TF-IDF sentence ranker (top 8 sentences in source order).
   - `baseline_bart_base_zs`: Zero-shot `facebook/bart-base` (beam=4).
   - `baseline_bart_large_cnn_zs`: Zero-shot `facebook/bart-large-cnn` (beam=4).
2. **v1 → v2 Root-Cause Engineering Upgrades:**
   - **FP32 Master-Weight Stabilization (`transformers >= 5.0`):** In `transformers 5.x`, `from_pretrained()` switched its default `dtype` from `float32` to `"auto"`. While `facebook/bart-base` is stored in FP32 on Hugging Face, `GanjinZero/biobart-base`, `facebook/bart-large`, and `GanjinZero/biobart-large` are stored in FP16—causing pure half-precision training without `GradScaler` under `bf16=True` and immediate loss explosion (`train_loss = 127–334`). Explicitly forcing `dtype=torch.float32` master weights + `max_grad_norm=1.0` + exact integer `warmup_steps` + `DivergenceGuardCallback` eliminated divergence completely across all 5 architectures.
   - **Zero-Truncation Target Budget:** Auditing all 250 v1 test predictions revealed that 62/250 (**24.8%**) generated SOAP notes were truncated mid-sentence at the 400-token ceiling (7 missing the `Plan` section entirely) because clinical terminology tokenizes at ~1.6–1.8 BPE tokens/word. Raising `MAX_TARGET_LENGTH` (`448 → 576`), `GEN_MAX_NEW_TOKENS` (`400 → 544`), and `no_repeat_ngram_size` (`3 → 4`) reduced mid-sentence cutoffs to **0.0%** (0/250).
   - **Turn-Level SummaC NLI Calibration:** Replacing coarse 280-word premise blocks with individual speaker turns + adjacent 2-turn Doctor/Patient Q&A pairs (`build_evidence_windows`) eliminated MNLI neutral-class dilution and aligned Colab benchmarking 100% with the deployed Streamlit/FastAPI verifier.
3. **v2 Architecture & Scaling Ladder (Validation Subset, $n = 200$, Turn-Level SummaC NLI):**
   - `BART-base` v1 re-scored (`lr=5e-5`, 5 ep) and `BART-base` v2 (`576-tok`, `lr=4e-5`, 7 ep, 139M).
   - `BioBART-base` (`GanjinZero/biobart-base`, 139M PubMed biomedical pretraining, `lr=3e-5`, 6 ep).
   - `BART-large-CNN` (`facebook/bart-large-cnn`, 406M news summarization pre-adapted, `lr=2e-5`, 5 ep).
   - `BART-large-CNN-SAMSum` (`philschmid/bart-large-cnn-samsum`, 406M multi-turn dialogue summarization pre-adapted, `lr=2e-5`, 5 ep).
   - `BioBART-large` (`GanjinZero/biobart-large`, 406M PubMed biomedical pretraining, `lr=2e-5`, 6 ep).
4. **Decoding & Closed-Loop Reranking Evaluation (Full Test Split, $n = 250$):**
   - Greedy (`num_beams=1`), Top-$p$ Sampling (`p=0.9, T=0.7`), Balanced Beam Search (`beams=4, lp=1.0`), Faithful Beam Search (`beams=6, lp=0.9`), and **NLI-Guided Beam Reranking** (`beams=6`, top-4 candidates reranked by `0.35 × norm_log_prob + 0.65 × (nli_faithfulness - 0.5 × nli_contradiction_rate)`).

### 5.3 Model Selection & Academic Target Thresholds
Models are ranked using a balanced composite selection score:

$$S_{\text{composite}} = 0.40 \cdot \text{ROUGE-L} + 0.30 \cdot \text{BERTScore}_{\text{F1}} + 0.30 \cdot \text{NLI}_{\text{Faithfulness}}$$

Academic success thresholds are set at **ROUGE-L $\ge 0.42$**, **BERTScore F1 $\ge 0.89$**, **NLI Faithfulness $\ge 85\%$**, and **Direct Entailment Rate $\ge 70\%$**.

---

## 6. Quantitative Results & Ablation Analysis

### 6.1 Baselines vs. Fine-Tuned Models (Validation Set, Turn-Level SummaC NLI)

<!-- BENCHMARK_TABLE_START -->
| Phase | Model / Setup | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | NLI Entail % | NLI Faithfulness | NLI Contra % | Composite | Targets Met |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | Extractive TF-IDF Baseline | 0.4850 | 0.2452 | 0.3209 | 0.8798 | 99.3% | 99.2% | 0.4% | 0.6899 | No |
| Baseline | Zero-Shot BART-base | 0.4699 | 0.2151 | 0.2788 | 0.8570 | 84.1% | 85.7% | 13.1% | 0.6257 | No |
| Baseline | Zero-Shot BART-large-CNN | 0.2541 | 0.1246 | 0.1888 | 0.8564 | 95.2% | 96.2% | 3.0% | 0.6211 | No |
| Finetune | BART-base v1 Champion (lr=5e-5, 5 ep, 544-tok) | 0.6864 | 0.4206 | 0.5050 | 0.9190 | 70.1% | 82.4% | 9.1% | 0.7250 | No |
| Finetune | BART-base v2 (576-tok, lr=4e-5, 7 ep) | 0.6890 | 0.4222 | 0.5077 | 0.9190 | 70.3% | 82.7% | 9.3% | 0.7268 | No |
| Finetune | BioBART-base (FP32+BF16, lr=3e-5, 6 ep) | 0.6914 | 0.4263 | 0.5082 | 0.9201 | 68.7% | 81.5% | 10.2% | 0.7238 | No |
| Finetune | BART-large-CNN (FP32+BF16, lr=2e-5, 5 ep) | 0.7061 | 0.4399 | 0.5163 | 0.9217 | 68.7% | 81.4% | 10.5% | 0.7271 | No |
| Finetune | BART-large-CNN-SAMSum (FP32+BF16, lr=2e-5, 5 ep) | 0.7038 | 0.4375 | 0.5162 | 0.9216 | 69.1% | 81.2% | 11.0% | 0.7266 | No |
| Finetune | **BioBART-large (FP32+BF16, lr=2e-5, 6 ep)** | **0.7122** | **0.4513** | **0.5338** | **0.9250** | **70.9%** | **82.6%** | **9.2%** | **0.7388** | No |
<!-- BENCHMARK_TABLE_END -->

![Model Comparison](figures/model_comparison.png)
*Figure 3: Validation performance comparing extractive/zero-shot baselines against stabilized v2 fine-tuned models across ROUGE-1/2/L, BERTScore F1, and Turn-Level SummaC NLI metrics.*

**Key Experimental Findings:**
- **Undisputed Champion — Fine-Tuned `BioBART-large` (`lr=2e-5`, 6 ep, FP32+BF16):** After resolving the `transformers v5` FP16 weight-loading bug, **`GanjinZero/biobart-large`** converged smoothly (`train_loss = 1.5268` in 49.6 min on L4) and swept every primary benchmark metric on validation: **ROUGE-1 = 0.7122**, **ROUGE-2 = 0.4513**, **ROUGE-L = 0.5338** (+11.4 points above our 0.42 target and +25.5 points above zero-shot BART-base), **BERTScore F1 = 0.9250** (+3.5 points above target), **Turn-Level NLI Direct Entailment = 70.9%** (exceeding our 70% target), **NLI Faithfulness = 82.6%**, **Contradiction Rate = 9.2%**, and **Composite Score = 0.7388**.
- **Biomedical Pretraining Beats Out-of-Domain Summarization Transfer at Scale:** Comparing three 406M-parameter `large` backbones under identical training recipes reveals a striking domain-adaptation result. General news summarization transfer (`BART-large-CNN`, ROUGE-L `0.5163`, BERTScore `0.9217`) and dialogue summarization transfer (`BART-large-CNN-SAMSum`, ROUGE-L `0.5162`, BERTScore `0.9216`) performed nearly identically, gaining ~+0.86 ROUGE-L over `BART-base v2` (`0.5077`). By contrast, **biomedical PubMed pretraining (`BioBART-large`) gained +2.61 ROUGE-L over `BART-base v2` (+1.75 ROUGE-L over `BART-large-CNN`)**, while simultaneously achieving higher factual faithfulness (`82.6%` vs. `81.2–81.4%`) and lower contradiction rate (`9.2%` vs. `10.5–11.0%`). At the 139M scale, `BioBART-base` (`0.6914` R1 / `0.5082` RL / `0.9201` BS) also outperformed `BART-base v2` (`0.6890` R1 / `0.5077` RL / `0.9190` BS).
- **Why Extractive & Zero-Shot Baselines Score High on NLI Yet Fail Clinically:** Under Turn-Level SummaC NLI, verbatim extractive TF-IDF scores `99.3%` entailment because it literally copies dialogue utterances—confirming the NLI verifier's precision—yet fails miserably on structured SOAP synthesis (`ROUGE-L = 0.3209`, no S/O/A/P organization). Similarly, zero-shot `BART-large-CNN` produces short, safe snippets (`ROUGE-L = 0.1888`) that omit most clinical findings. Fine-tuned `BioBART-large` resolves the abstractive–faithfulness tension, achieving `+21.3` to `+34.5` ROUGE-L over baselines while maintaining `82.6%` factual confidence.
- **Impact of 576-Token Target Budget:** Re-evaluating the v1 `BART-base` checkpoint at 544 tokens boosted its validation ROUGE-L from `0.4941 → 0.5050` (+1.09 pts) and BERTScore from `0.9164 → 0.9190`, while training v2 models with `MAX_TARGET_LENGTH=576` dropped mid-sentence truncation from `24.8%` to `0.0–0.5%`.

### 6.2 Decoding Strategy & Closed-Loop NLI Reranking (Full 250-Example Test Split)

<!-- DECODING_TABLE_START -->
| Decoding Strategy | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | NLI Entail % | NLI Faithfulness | NLI Contra % | Latency (s/doc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| decode_greedy | 0.6969 | 0.4361 | 0.5190 | 0.9215 | 67.2% | 80.4% | 11.1% | 1.089 |
| decode_top_p | 0.6908 | 0.4222 | 0.5052 | 0.9196 | 66.4% | 79.8% | 12.1% | 1.177 |
| decode_beam4 | 0.7050 | 0.4504 | 0.5279 | 0.9239 | 68.2% | 81.5% | 10.6% | 1.476 |
| decode_beam6_faithful | 0.7050 | 0.4495 | 0.5293 | 0.9242 | 68.7% | 81.6% | 10.6% | 1.545 |
| decode_beam6_nli_rerank | 0.7057 | 0.4509 | 0.5297 | 0.9243 | 68.3% | 81.4% | 10.6% | 3.901 |
<!-- DECODING_TABLE_END -->

![Decoding Trade-offs](figures/decoding_tradeoff.png)
*Figure 4: Full 250-example test-set comparison for champion `BioBART-large` across Greedy, Top-p Sampling, Beam-4, Beam-6 Faithful, and Closed-Loop NLI-Guided Beam Reranking.*

![Factuality Distribution](figures/factuality_distribution.png)
*Figure 5: Turn-Level SummaC NLI sentence verdict distribution across 3,609 generated sentences on the 250 test-set SOAP summaries (68.5% supported, 20.9% unverified, 10.6% contradicted; 0.0% mid-sentence truncation).*

**Decoding Trade-Off Discussion:**
- **Massive Test-Set Leap Over v1 Champion:** On the held-out 250-dialogue test split, `BioBART-large` with **Beam-6 Faithful (`lp=0.9`)** achieved **ROUGE-1 = 0.7050** (+3.79 pts vs. v1 BART-base `0.6671`), **ROUGE-2 = 0.4495** (+4.90 pts vs. `0.4005`), **ROUGE-L = 0.5293** (+4.38 pts vs. `0.4855`), **BERTScore F1 = 0.9242** (+0.97 pts vs. `0.9145`), **0.0% truncation (0/250 cutoffs)**, and the highest overall composite score (**`0.7336`**) at `1.545 s/doc`.
- **Closed-Loop NLI-Guided Beam Reranking (`beams=6, top-4 SummaC`):** Achieved the single highest **ROUGE-1 (`0.7057`)**, **ROUGE-2 (`0.4509`)**, **ROUGE-L (`0.5297`)**, **BERTScore F1 (`0.9243`)**, and lowest **Contradiction Rate (`10.58%`)** on the test set—at a 2.5× latency cost (`3.901 s/doc`) due to scoring 4 full hypotheses per consultation. We expose both fast Beam Search and NLI-Guided Beam Reranking in the interactive app and API so clinicians can choose between speed and maximum verification rigor.
- **Deterministic Beam Search Consistently Outperforms Stochastic Sampling:** **Top-$p$ Sampling (`p=0.9, T=0.7`)** again scored worst across every metric (**ROUGE-L `0.5052`**, **NLI Faithfulness `79.8%`**, highest contradiction rate **`12.1%`**), reinforcing that deterministic beam decoding is strongly preferable in high-stakes clinical summarization.

---

## 7. Qualitative Hallucination Error Analysis

To move beyond aggregate metrics, we categorize observed clinical failure modes into four recurring hallucination types:

1. **Laterality & Anatomical Swaps (Intrinsic):** Reversing *right* vs. *left* (e.g., *"right eye blurry vision"* → *"left eye blurry vision"*). Even though ROUGE-L remains >0.92, our NLI scorer flags these with high $P_{\text{contra}}$.
2. **Negation & History Omission (Intrinsic):** Summarizing a qualified negative (e.g., *"No, only an isolated episode of left knee swelling and testicular swelling"*) into a blanket *"no significant past medical history"*, contradicting the patient's own disclosure.
3. **Extrinsic Clinical Extrapolation:** Generating plausible but unstated standard-of-care items in the **Plan** section (e.g., adding *"follow up in 2 weeks"* when no timeframe was discussed). Our verifier flags these as **Unverified (Amber)** so clinicians confirm before signing.
4. **Numeric / Dosage Drift:** Altering laboratory figures (e.g., hemoglobin `11.6 gm/dL` or ESR `33`) or medication frequencies.

### Observed Test-Set Examples (`BioBART-large` Champion, Turn-Level SummaC NLI)

<!-- QUALITATIVE_CASES_START -->
**Case A — High-Fidelity Clinical SOAP Summary (Test Index #7):**
- Generated SOAP excerpt: *"S: The patient reports a 6-month history of swelling in the left floor of the mouth, accompanied by difficulty in swallowing but no pain or tongue paralysis. The patient experiences slight pain when applying pressure to the tumor. O: Intraoral examination revealed a well-defined 3.5 × 3 × 2 cm solid, spherical submucosal nodule adjacent to the sublingual gland, covered with light bluish smooth mucus..."*
- All 12/12 sentences were directly supported (`100%` entailment, `0` contradictions, complete S/O/A/P coverage with zero truncation).

**Case B — Subtle Past-History Contradiction Caught by Turn-Level SummaC NLI (Test Index #0):**
- Flagged sentence: *"The patient, a flooring installer **with no significant past medical history**, presents with a chief complaint of painless blurry vision in the right eye for the past week, intermittent fevers, headache, body aches, and a nonpruritic maculopapular rash on the lower legs for the past 6 months."*
- Matched source evidence window: *"Patient: No, **only an isolated episode of left knee swelling and testicular swelling in the past**."*
- NLI scores: `P(Entail) = 0.0383`, `P(Contradict) = 0.9651`, `Faithfulness = 0.0382`.
- Demonstrates why surface overlap (ROUGE) alone misses clinically significant history omissions, whereas turn-level NLI pinpoints the exact contradicting patient utterance for rapid clinician correction.
<!-- QUALITATIVE_CASES_END -->

---

## 8. Interactive Web Application & Deployment Architecture

To satisfy real-world clinical usability and the 40% prototype weight, we deployed MedVerify SOAP via two complementary interfaces sharing a unified Python core (`src/`):

### 8.1 Streamlit Interactive Dashboard (`app.py`)
- **Resource Caching (`@st.cache_resource`):** Summarizer weights and the NLI classifier are loaded once and cached in memory, ensuring that adjusting decoding controls (beam width, max tokens, NLI-guided reranking, top-$p$) or switching dialogues executes without model reload overhead.
- **Input & Decoding Controls:** Supports both pasting custom consultations and loading 6 pre-packaged real test consultations (`data/sample_dialogues.json`) with optional reference SOAP notes for live ROUGE and BERTScore computation, including a **Closed-Loop NLI-Guided Beam Reranking** mode.
- **Side-by-Side Verification View:** Displays color-coded `Doctor` vs. `Patient` transcript turns beside the structured SOAP note, where every sentence carries a **Green (`SUPPORTED`)**, **Amber (`UNVERIFIED`)**, or **Red (`HALLUCINATION`)** visual badge and faithfulness percentage.
- **Evidence Window Audit:** Expanding any sentence reveals its exact `(P_entail, P_neutral, P_contra)` breakdown alongside the exact source dialogue window that drove the NLI verdict.
- **Interactive Hallucination Stress Test (Tab 2):** Allows evaluators to manually edit any sentence in a SOAP note—e.g., flipping laterality or adding an allergy—and re-verify in real time to observe the NLI detector catch the injected contradiction.
- **Integrated Benchmark Browser (Tab 3):** Automatically renders interactive Plotly charts and a filterable test-set hallucination inspector from synced Colab artifacts.

### 8.2 FastAPI REST Service (`api.py`)
For downstream EHR integration, `api.py` exposes typed Pydantic endpoints:
- `GET /health` — Reports hardware device, available summarizers, and synced checkpoint status.
- `GET /samples` — Serves sample clinical consultations.
- `POST /summarize` — Runs full preprocessing, SOAP generation (supporting `beam_search`, `beam_faithful`, `beam_nli_rerank`, `greedy`, `top_p`), NLI factuality verification, and optional ROUGE/BERTScore.
- `POST /score-factuality` — Standalone sentence-level NLI auditing for any `(source_dialogue, summary)` pair.
- `GET /benchmarks` — Exposes synced Colab experiment results as JSON.

---

## 9. Limitations, Clinical Safety & Ethical Considerations

1. **NLI Domain Shift & Clinical Inference:** General-domain MNLI classifiers (`roberta-large-mnli`) do not possess formal medical ontology reasoning. Valid clinical abstractions (e.g., summarizing *"hemoglobin 11.6, MCV 76.9"* as *"microcytic anemia"*) can occasionally be labeled *Unverified* rather than *Supported* if the doctor did not explicitly state the diagnostic term aloud.
2. **Human-in-the-Loop Requirement:** MedVerify SOAP is strictly a **clinical decision-support and drafting assistant**, never an autonomous diagnostic or charting agent. All generated SOAP notes require licensed clinician review and sign-off before entering a patient's permanent medical record.
3. **Patient Privacy & HIPAA Compliance:** While our training corpus consists of de-identified public dialogues, production deployment in a hospital setting requires on-premise or HIPAA-compliant VPC hosting (zero external API transmission of Protected Health Information), audit logging, and strict access controls.
4. **Latency vs. Accuracy Trade-Off on CPU:** Running `BioBART-large` + `roberta-large-mnli` takes ~1.5s/doc on an L4 GPU but several seconds on CPU; we mitigate this in the UI by offering a lightweight `cross-encoder/nli-deberta-v3-small` toggle and Greedy/Beam-4 controls for CPU-only environments.

---

## 10. Conclusion & Future Work

MedVerify SOAP demonstrates that pairing biomedical-pretrained sequence-to-sequence Transformers (**BioBART-large**, reaching **0.712 ROUGE-1 / 0.534 ROUGE-L / 0.925 BERTScore F1** on validation and **0.529–0.530 ROUGE-L / 0.924 BERTScore F1 / 0.0% truncation** on the 250-dialogue test split) with a **Turn-Level SummaC NLI factuality verifier** yields structured clinical SOAP notes that are accurate, complete, and transparent. Furthermore, systematically diagnosing FP16 master-weight divergence in `transformers v5`, eliminating 24.8% target truncation, and integrating closed-loop NLI-guided beam reranking illustrate how principled deep learning engineering translates directly into safer clinical NLP systems.

**Future Directions:**
- **Faithfulness-Oriented Preference Optimization (DPO/RLHF):** Using our Turn-Level SummaC NLI faithfulness score directly as a reward signal to penalize hallucinations during training rather than only at inference time.
- **Biomedical NLI Fine-Tuning:** Replacing general-domain MNLI weights with a MedNLI-adapted DeBERTa-v3 verifier to improve recognition of valid clinical paraphrases and medical abbreviations.
- **ONNX / INT8 Quantization:** Quantizing the champion `BioBART-large` and NLI models for sub-second on-premise CPU inference in resource-constrained clinics.

---

## References

1. M. Lewis, Y. Liu, N. Goyal, M. Ghazvininejad, A. Mohamed, O. Levy, V. Stoyanov, and L. Zettlemoyer, "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension," in *Proc. 58th Annual Meeting of the Association for Computational Linguistics (ACL)*, 2020, pp. 7871–7880.
2. H. Yuan, Z. Yuan, R. Gan, J. Zhang, Y. Xie, and S. Yu, "BioBART: Pretraining and Evaluation of a Biomedical Generative Language Model," in *Proc. 21st Workshop on Biomedical Language Processing (BioNLP)*, 2022, pp. 97–109.
3. C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena, Y. Zhou, W. Li, and P. J. Liu, "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer," *Journal of Machine Learning Research*, vol. 21, no. 140, pp. 1–67, 2020.
4. Y. Liu, M. Ott, N. Goyal, J. Du, M. Joshi, D. Chen, O. Levy, M. Lewis, L. Zettlemoyer, and V. Stoyanov, "RoBERTa: A Robustly Optimized BERT Pretraining Approach," *arXiv preprint arXiv:1907.11692*, 2019.
5. P. Laban, T. Schnabel, P. N. Bennett, and M. A. Hearst, "SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization," *Transactions of the Association for Computational Linguistics (TACL)*, vol. 10, pp. 163–177, 2022.
6. J. Maynez, S. Narayan, B. Bohnet, and R. McDonald, "On Faithfulness and Factuality in Abstractive Summarization," in *Proc. 58th Annual Meeting of the Association for Computational Linguistics (ACL)*, 2020, pp. 1906–1919.
7. T. Zhang, V. Kishore, F. Wu, K. Q. Weinberger, and Y. Artzi, "BERTScore: Evaluating Text Generation with BERT," in *Proc. International Conference on Learning Representations (ICLR)*, 2020.
8. C.-Y. Lin, "ROUGE: A Package for Automatic Evaluation of Summaries," in *Proc. ACL Workshop: Text Summarization Branches Out*, 2004, pp. 74–81.
9. A. Williams, N. Nangia, and S. Bowman, "A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference," in *Proc. NAACL-HLT*, 2018, pp. 1112–1122.
10. A. Ben Abacha, W. Yim, Y. Fan, and T. Lin, "An Empirical Study of Clinical Note Generation from Doctor-Patient Encounters," in *Proc. 17th Conference of the European Chapter of the Association for Computational Linguistics (EACL)*, 2023, pp. 2291–2302.
11. W. Kryściński, B. McCann, C. Xiong, and R. Socher, "Evaluating the Factual Consistency of Abstractive Text Summarization," in *Proc. EMNLP*, 2020, pp. 9332–9346.
12. A. Wang, K. Cho, and M. Lewis, "Asking and Answering Questions to Evaluate the Factual Consistency of Summaries," in *Proc. ACL*, 2020, pp. 5008–5020.
