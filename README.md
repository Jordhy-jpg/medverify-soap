# MedVerify SOAP — Clinical Dialogue Summarization & NLI Factuality Scoring

An end-to-end NLP deep learning system that fine-tunes lightweight sequence-to-sequence Transformers (**BART-base** / **BioBART-base**) to convert doctor–patient consultations into structured **clinical SOAP notes** (*Subjective, Objective, Assessment, Plan*), paired with a **SummaC-style Natural Language Inference (NLI) Factuality Scorer** (`FacebookAI/roberta-large-mnli`) to flag potential hallucinations at the sentence level.

---

## Project Structure

```text
deep-learning-summariser/
├── Deep_Learning_Summariser.ipynb   # Automated overnight Colab L4 training & benchmark notebook
├── build_colab_notebook.py          # Reproducible generator for the Colab notebook
├── pyproject.toml                   # Project metadata & dependencies managed by uv
├── uv.lock                          # Reproducible dependency lockfile
├── .python-version                  # Pinned Python version for uv
├── app.py                           # Interactive Streamlit web app (@st.cache_resource)
├── api.py                           # FastAPI REST backend (/summarize, /score-factuality, /benchmarks)
├── src/
│   ├── config.py                    # Model presets, paths, academic target thresholds
│   ├── preprocessing.py             # Text cleaning, speaker-turn parsing, SOAP extraction, chunking
│   ├── summarizer.py                # Seq2Seq (Colab checkpoint / BioBART / BART) + TF-IDF baseline
│   ├── factuality.py                # Sentence-level NLI verifier with evidence window tracking
│   ├── metrics.py                   # ROUGE-1/2/L, BERTScore P/R/F1, composite score
│   └── pipeline.py                  # Unified MedicalSOAPPipeline
├── scripts/
│   ├── sync_from_drive.py           # Pulls Colab weights, CSVs, predictions & plots from Google Drive
│   ├── populate_report.py           # Auto-populates benchmark tables in docs/final_report.md
│   └── generate_diagrams.py         # Generates high-DPI architecture & NLI diagrams
├── data/
│   └── sample_dialogues.json        # 6 real clinical test consultations + reference SOAP notes
├── docs/
│   ├── proposal.md                  # Week 6 Project Proposal (1–2 pages)
│   ├── final_report.md              # 10–15 page IEEE/APA Final Report (auto-populated from Colab)
│   ├── demo_video_script.md         # Timed 4:30 demo video script & storyboard
│   └── figures/                     # System architecture & NLI verification diagrams
└── tests/                           # Pytest unit & FastAPI integration test suite
```

---

## Quick Start

### 1. Environment Setup (with [uv](https://docs.astral.sh/uv/))
Install `uv` if you don't already have it (`curl -LsSf https://astral.sh/uv/install.sh | sh`), then sync the managed environment and locked dependencies:
```bash
uv sync
```

### 2. Sync Trained Model & Results from Google Colab (via Drive)
After running `Deep_Learning_Summariser.ipynb` on Google Colab, pull the winning model checkpoint, benchmark CSVs, test predictions, and plots into `artifacts_from_colab/`:
```bash
uv run python scripts/sync_from_drive.py
uv run python scripts/populate_report.py
```

### 3. Launch the Interactive Streamlit Web App
```bash
uv run streamlit run app.py
```
Features:
- **Live SOAP Summarizer & Factuality Dashboard:** Side-by-side Doctor–Patient transcript vs. color-coded SOAP note (**Green** = supported, **Amber** = unverified, **Red** = potential hallucination), with sentence-level evidence inspection and live ROUGE/BERTScore.
- **Interactive Hallucination Stress Test:** Edit any sentence (e.g., flip laterality or invent an allergy) and re-score live to see NLI catch the contradiction.
- **Colab Benchmarks & Error Analysis:** Interactive Plotly comparisons across baselines, fine-tuned runs, and decoding strategies.

### 4. Launch the FastAPI REST Service (Optional)
```bash
uv run uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger docs are served at `http://localhost:8000/docs`.

### 5. Run Tests
```bash
uv run pytest -v
```
