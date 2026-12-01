"""Text cleaning, clinical dialogue parsing, SOAP section extraction, and chunking."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

try:
    import nltk

    def _sent_tokenize(text: str) -> List[str]:
        try:
            return nltk.sent_tokenize(text)
        except LookupError:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            return nltk.sent_tokenize(text)
except ImportError:
    def _sent_tokenize(text: str) -> List[str]:
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


SOAP_SECTION_PATTERN = re.compile(
    r"^(?P<key>S|O|A|P|Subjective|Objective|Assessment|Plan)\s*:\s*(?P<body>.*)$",
    flags=re.IGNORECASE,
)

SPEAKER_TURN_PATTERN = re.compile(
    r"^(?P<speaker>Doctor|Physician|Clinician|Nurse|Patient|Caregiver|Family|Speaker\s*\d+)\s*:\s*(?P<utterance>.*)$",
    flags=re.IGNORECASE,
)

SECTION_CANONICAL = {
    "s": "Subjective",
    "subjective": "Subjective",
    "o": "Objective",
    "objective": "Objective",
    "a": "Assessment",
    "assessment": "Assessment",
    "p": "Plan",
    "plan": "Plan",
}


def clean_text(text: str) -> str:
    """Normalize line endings, collapse repeated spaces, and trim whitespace."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_dialogue_turns(dialogue: str) -> List[Dict[str, str]]:
    """Split a raw doctor-patient transcript into structured speaker turns."""
    cleaned = clean_text(dialogue)
    if not cleaned:
        return []

    turns: List[Dict[str, str]] = []
    for line in cleaned.split("\n"):
        line = line.strip()
        if not line:
            continue
        match = SPEAKER_TURN_PATTERN.match(line)
        if match:
            raw_speaker = match.group("speaker").strip().title()
            role = (
                "doctor"
                if raw_speaker.lower() in {"doctor", "physician", "clinician", "nurse"}
                else "patient"
            )
            turns.append(
                {
                    "speaker": raw_speaker,
                    "role": role,
                    "text": match.group("utterance").strip(),
                }
            )
        elif turns:
            # Continuation of previous speaker turn
            turns[-1]["text"] = f"{turns[-1]['text']} {line}".strip()
        else:
            turns.append({"speaker": "Transcript", "role": "other", "text": line})
    return turns


def parse_soap_sections(soap_text: str) -> Dict[str, str]:
    """Extract Subjective, Objective, Assessment, and Plan sections from a SOAP note.

    If the text does not contain explicit SOAP headers (e.g., zero-shot baseline output),
    returns ``{"General": cleaned_text}``.
    """
    cleaned = clean_text(soap_text)
    if not cleaned:
        return {}

    sections: Dict[str, List[str]] = {}
    current_section: Optional[str] = None

    for line in cleaned.split("\n"):
        line = line.strip()
        if not line:
            continue
        match = SOAP_SECTION_PATTERN.match(line)
        if match:
            current_section = SECTION_CANONICAL[match.group("key").lower()]
            sections.setdefault(current_section, [])
            body = match.group("body").strip()
            if body:
                sections[current_section].append(body)
        else:
            if current_section is None:
                current_section = "General"
                sections.setdefault(current_section, [])
            sections[current_section].append(line)

    return {k: " ".join(v).strip() for k, v in sections.items() if " ".join(v).strip()}


def split_summary_sentences(summary: str, min_words: int = 4) -> List[Dict[str, str]]:
    """Split a SOAP summary into sentence records with their parent SOAP section.

    Matches the sentence segmentation used in the Colab NLI evaluation pipeline while
    preserving section labels for the interactive dashboard.
    """
    cleaned = clean_text(summary)
    if not cleaned:
        return []

    records: List[Dict[str, str]] = []
    current_section = "General"

    for line in cleaned.split("\n"):
        line = line.strip()
        if not line:
            continue
        match = SOAP_SECTION_PATTERN.match(line)
        if match:
            current_section = SECTION_CANONICAL[match.group("key").lower()]
            body = match.group("body").strip()
        else:
            body = line

        if not body:
            continue
        for sent in _sent_tokenize(body):
            sent = sent.strip()
            if len(sent.split()) >= min_words:
                records.append({"section": current_section, "sentence": sent})

    if not records and cleaned:
        records.append({"section": "General", "sentence": cleaned})
    return records


def chunk_source_text(
    text: str,
    window_words: int = 280,
    stride_words: int = 140,
) -> List[Dict[str, object]]:
    """Split source dialogue into overlapping word windows to prevent NLI truncation."""
    cleaned = clean_text(text)
    words = cleaned.split()
    if not words:
        return []
    if len(words) <= window_words:
        return [
            {
                "chunk_id": 0,
                "start_word": 0,
                "end_word": len(words),
                "text": cleaned,
            }
        ]

    chunks: List[Dict[str, object]] = []
    start = 0
    cid = 0
    while start < len(words):
        end = min(start + window_words, len(words))
        chunks.append(
            {
                "chunk_id": cid,
                "start_word": start,
                "end_word": end,
                "text": " ".join(words[start:end]),
            }
        )
        if end == len(words):
            break
        start += stride_words
        cid += 1
    return chunks


def build_evidence_windows(text: str, max_window_words: int = 160) -> List[Dict[str, object]]:
    """Decompose a clinical dialogue into granular SummaC-style evidence windows.

    MNLI-trained NLI models (RoBERTa-large-MNLI, DeBERTa-v3-NLI) are calibrated on
    short premises (1-3 sentences). Feeding 280+ word multi-turn blocks dilutes
    entailment signals toward NEUTRAL. Instead, we build:
      - Individual speaker turns (truncated/split if > max_window_words), AND
      - Adjacent 2-turn Doctor/Patient Q&A pairs (capturing "Doctor: Any allergies?
        Patient: No." context cleanly).
    For non-dialogue prose, falls back to overlapping 2-sentence windows.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    turns = parse_dialogue_turns(cleaned)
    windows: List[Dict[str, object]] = []
    wid = 0

    def _add_window(w_text: str) -> None:
        nonlocal wid
        words = w_text.split()
        if len(words) <= max_window_words:
            windows.append({"chunk_id": wid, "text": w_text})
            wid += 1
        else:
            # Split long monologue turns into overlapping sentence/word sub-windows
            stride = max(max_window_words // 2, 40)
            s = 0
            while s < len(words):
                e = min(s + max_window_words, len(words))
                windows.append({"chunk_id": wid, "text": " ".join(words[s:e])})
                wid += 1
                if e == len(words):
                    break
                s += stride

    has_dialogue_turns = len(turns) >= 2 and any(t["role"] in {"doctor", "patient"} for t in turns)
    if has_dialogue_turns:
        for i, turn in enumerate(turns):
            single = f"{turn['speaker']}: {turn['text']}"
            _add_window(single)
            if i + 1 < len(turns):
                nxt = turns[i + 1]
                pair = f"{single} {nxt['speaker']}: {nxt['text']}"
                if len(pair.split()) <= max_window_words:
                    _add_window(pair)
    else:
        sents = _sent_tokenize(cleaned)
        if not sents:
            return [{"chunk_id": 0, "text": cleaned}]
        for i, sent in enumerate(sents):
            _add_window(sent)
            if i + 1 < len(sents):
                _add_window(f"{sent} {sents[i + 1]}")

    return windows


def compute_input_stats(
    text: str,
    tokenizer=None,
    max_length: int = 1024,
) -> Dict[str, object]:
    """Compute word, turn, and token statistics including truncation detection."""
    cleaned = clean_text(text)
    words = cleaned.split()
    turns = parse_dialogue_turns(cleaned)
    if tokenizer is not None:
        token_ids = tokenizer.encode(cleaned, add_special_tokens=True, truncation=False)
        token_count = len(token_ids)
    else:
        # Approximate BPE token count (~1.3x words for clinical English)
        token_count = int(round(len(words) * 1.3))
    return {
        "word_count": len(words),
        "turn_count": len(turns),
        "token_count": token_count,
        "max_length": max_length,
        "was_truncated": token_count > max_length,
    }
