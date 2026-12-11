# MedVerify SOAP — Clinical Dialogue Summarization & NLI Factuality Scoring

An end-to-end NLP deep learning system that fine-tunes sequence-to-sequence Transformers (champion **BioBART-large**, alongside **BioBART-base**, **BART-base**, and **BART-large** baselines) to convert doctor–patient consultations into structured **clinical SOAP notes** (*Subjective, Objective, Assessment, Plan*), paired with a **SummaC-style Natural Language Inference (NLI) Factuality Scorer** (`FacebookAI/roberta-large-mnli`) to flag potential hallucinations at the sentence level.

---

## Documentation

- **Training & Benchmark Notebook (Google Colab):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1tN_54dx9l7pb89YWE81dgIIcnsYJDWFT) — [Deep Learning Summariser](https://colab.research.google.com/drive/1tN_54dx9l7pb89YWE81dgIIcnsYJDWFT)
- **Project Proposal:** [docs/proposal.md](docs/proposal.md)
- **Final Report:** [docs/final_report.md](docs/final_report.md)
- **Demo Video Script:** [docs/demo_video_script.md](docs/demo_video_script.md)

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

### 2. Download the Fine-Tuned Champion Model from Google Drive
The benchmark CSVs, JSON metadata, test predictions, and plots are already included in `artifacts_from_colab/`. To run with the fine-tuned **BioBART-large** champion weights (~1.51 GB, gitignored):

1. Open the shared Google Drive folder: [DeepLearningSummariser on Google Drive](https://drive.google.com/drive/folders/1Zg4i-N917264E7sDTJffAn91rBGSo0nE)
2. Right-click the **`best_model`** folder and select **Download** (Google Drive will zip it automatically).
3. Unzip the download and move the `best_model/` folder into `artifacts_from_colab/` so the directory contains:
   ```text
   artifacts_from_colab/best_model/
   ├── config.json
   ├── generation_config.json
   ├── model.safetensors
   ├── tokenizer.json
   └── tokenizer_config.json
   ```
4. *(Optional)* If you re-run [`Deep_Learning_Summariser.ipynb`](https://colab.research.google.com/drive/1tN_54dx9l7pb89YWE81dgIIcnsYJDWFT) on Colab and download updated benchmark CSVs/JSONs into `artifacts_from_colab/`, refresh the tables in `docs/final_report.md` with:
   ```bash
   uv run python scripts/populate_report.py
   ```

> **Note:** If you skip this step, the app still runs using zero-shot HuggingFace models (`BioBART-base`, `BART-base`, `BART-large-CNN`) and the TF-IDF baseline.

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
