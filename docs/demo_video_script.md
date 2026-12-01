# Demo Video Script & Storyboard (Target Runtime: 4:30)

**Deliverable Weight:** 20%  
**Constraint:** Strictly under 5:00 minutes, clear audio, live application demo + performance insights.  
**Pre-Recording Checklist:**
- [ ] Sync Colab results: `uv run python scripts/sync_from_drive.py`
- [ ] Start Streamlit app: `uv run streamlit run app.py` (confirm sidebar shows green *"Colab Fine-Tuned Weights Loaded"* badge)
- [ ] Pre-run Case 1 once before recording so `@st.cache_resource` has warm model weights in memory (fast live clicks!)
- [ ] Set browser zoom to 100%, hide bookmarks bar, and test microphone audio levels.

---

## Segment 1: Problem Overview & Motivation (0:00 – 0:45)

**Visual:** Title slide or `docs/figures/system_architecture.png` on screen.

> **Narration:**  
> "Hi everyone! Today I'm presenting **MedVerify SOAP**, an end-to-end deep learning system for **medical clinical dialogue summarization with real-time factuality scoring**.  
> Doctors spend hours every day converting patient conversations into structured SOAP notes—Subjective, Objective, Assessment, and Plan. While neural summarizers can automate this, they suffer from a dangerous flaw: **hallucinations**. A model might write 'left eye' instead of 'right eye', or invent a medication allergy that the patient never mentioned.  
> Worse, traditional metrics like ROUGE only check word overlap—they can give a high score to a fluent summary that contains a critical medical error. Our goal was to build a lightweight, domain-adapted summarizer paired with a sentence-level Natural Language Inference verifier that flags potential hallucinations in real time."

---

## Segment 2: System Architecture & Sliding-Window NLI (0:45 – 1:30)

**Visual:** Switch briefly from `system_architecture.png` to `sliding_window_nli.png`.

> **Narration:**  
> "Here's how the dual-model architecture works. We fine-tuned lightweight sequence-to-sequence Transformers—comparing general-domain **BART-base** against biomedical-pretrained **BioBART-base**—on **10,000 clinical consultations** from the `medical-dialogue-to-soap-summary` dataset.  
> Once a SOAP note is generated, our secondary **Factuality Engine** splits it into individual sentences and evaluates each one using **RoBERTa-large-MNLI**. Because clinical transcripts can exceed RoBERTa's 512-token limit, we implemented a **SummaC-style sliding window**—chunking the source dialogue into overlapping 280-word windows—so no clinical fact at the end of a consultation is ever truncated. Each sentence receives a direct entailment probability, a contradiction probability, and an overall faithfulness confidence score."

---

## Segment 3: Live Web Application Walkthrough (1:30 – 3:15)

**Visual:** Switch to the live Streamlit app (`app.py`).

### 3A. Live Summarization & Factuality Dashboard (1:30 – 2:30)
- **Action:** Show the sidebar (Fine-tuned Champion model loaded, `@st.cache_resource` active, decoding controls: Beam Search, Max Tokens, Beam Width).
- **Action:** Select **Clinical Case 1** (painless blurry vision in right eye + rash) and click **Generate SOAP Note & Verify Factuality**.
- **Action:** Scroll through the KPI cards (Factual Confidence %, Direct Entailment %, Contradictions, ROUGE-L), then show the **side-by-side view** (Doctor/Patient turns on left, Green/Amber/Red structured SOAP note on right).
- **Action:** Expand one sentence in **Sentence-Level NLI Evidence Audit** to reveal the exact source dialogue chunk supporting that sentence.

> **Narration:**  
> "Let's see the deployed Streamlit app in action. On the left sidebar, we can switch between our fine-tuned champion checkpoint and zero-shot baselines, and tune decoding parameters like beam width, max length, or top-p sampling. Model weights are cached with `@st.cache_resource` for fast interactive inference.  
> Let's load a real test consultation—a patient presenting with painless blurry vision in the right eye and a lower-leg rash—and click **Generate & Verify**.  
> At the top, the Factuality Dashboard displays our NLI Factual Confidence, Direct Entailment Rate, and reference ROUGE scores. Below, the side-by-side view compares the structured Doctor–Patient transcript on the left against the generated SOAP note on the right. Every sentence is color-coded: green for directly entailed facts, amber for unverified claims, and red for contradictions. And if a clinician clicks any sentence in the evidence audit panel, they can immediately verify the exact dialogue window that supports it."

### 3B. Live Hallucination Stress Test (2:30 – 3:15)
- **Action:** Click **Tab 2: Hallucination Stress Test**.
- **Action:** Edit `"right eye"` → `"left eye"` and add `"The patient has a severe allergy to penicillin."`, then click **Verify Candidate Summary**.
- **Action:** Point cursor at the newly flagged **RED (HALLUCINATION)** badge and its high `P(Contradict)`.

> **Narration:**  
> "To prove the verifier actually catches clinical errors, let's switch to our **Hallucination Stress Test** tab. I'll deliberately inject two dangerous clinical errors: changing 'right eye' to 'left eye' and inventing a severe penicillin allergy. When we re-verify, the NLI engine immediately drops the factual confidence and highlights the fabricated sentence in **red**—flagging it for clinician review before it ever enters a medical record."

---

## Segment 4: Experimental Benchmarks & Insights (3:15 – 4:10)

**Visual:** Click **Tab 3: Colab Benchmarks & Error Analysis** showing the bar charts and decoding table.

> **Narration:**  
> "Finally, here are our benchmark results from our NVIDIA L4 training experiments. Compared to the extractive TF-IDF and zero-shot BART baselines—which fail to produce structured SOAP sections—domain fine-tuning dramatically boosted every metric.  
> Our winning fine-tuned **BART-base (lr=5e-5, 5 epochs, label smoothing 0.05)** achieved **ROUGE-1 of 0.680**, **ROUGE-L of 0.494**—surpassing our 0.42 target by over 7 points—and a **BERTScore F1 of 0.916** on validation, up from just 0.241 ROUGE-L zero-shot.  
> On the full 250-dialogue test set, comparing decoding strategies confirmed a clear trade-off: **Beam Search (4 beams)** led across the board—**0.486 ROUGE-L**, **0.915 BERTScore F1**, and the lowest contradiction rate—whereas **Top-p sampling** scored lowest and introduced the highest factual drift."

---

## Segment 5: Limitations & Closing (4:10 – 4:30)

**Visual:** Return to the main dashboard view.

> **Narration:**  
> "Of course, automated NLI scoring is a clinical decision-support aid, not a replacement for physician sign-off—subtle medical inferences can occasionally be marked 'unverified' when paraphrased heavily. Overall, MedVerify SOAP demonstrates how combining lightweight domain adaptation with sliding-window NLI verification makes medical summarization far more transparent and trustworthy. Thanks for watching!"
