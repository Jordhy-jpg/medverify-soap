"""Unit tests for src.preprocessing."""

from src.preprocessing import (
    chunk_source_text,
    clean_text,
    compute_input_stats,
    parse_dialogue_turns,
    parse_soap_sections,
    split_summary_sentences,
)


def test_clean_text_normalizes_whitespace():
    raw = "Doctor:   Hello!\r\n\r\n\r\nPatient:\tI have a fever.  "
    assert clean_text(raw) == "Doctor: Hello!\n\nPatient: I have a fever."


def test_parse_dialogue_turns_handles_speakers_and_continuations():
    dialogue = (
        "Doctor: What brings you in today?\n"
        "Patient: I have had blurry vision in my right eye.\n"
        "It started one week ago.\n"
        "Doctor: Any pain or headache?"
    )
    turns = parse_dialogue_turns(dialogue)
    assert len(turns) == 3
    assert turns[0]["role"] == "doctor"
    assert turns[1]["role"] == "patient"
    assert "one week ago." in turns[1]["text"]
    assert turns[2]["role"] == "doctor"


def test_parse_soap_sections_extracts_all_four_sections():
    soap = (
        "S: Patient reports 3 days of fever and cough.\n"
        "O: Temperature 38.5 C, lungs clear bilaterally.\n"
        "A: Likely viral upper respiratory infection.\n"
        "P: Supportive care, hydration, and follow-up if worsening."
    )
    sections = parse_soap_sections(soap)
    assert list(sections.keys()) == ["Subjective", "Objective", "Assessment", "Plan"]
    assert "38.5 C" in sections["Objective"]


def test_parse_soap_sections_fallback_for_unstructured_baseline():
    text = "The patient visited the clinic with a cough and fever."
    sections = parse_soap_sections(text)
    assert sections == {"General": text}


def test_split_summary_sentences_preserves_sections():
    soap = (
        "S: Patient reports right eye blurry vision for one week. He denies eye pain.\n"
        "P: Start oral antibiotics and schedule ophthalmology follow-up."
    )
    sents = split_summary_sentences(soap)
    assert len(sents) == 3
    assert sents[0]["section"] == "Subjective"
    assert sents[1]["section"] == "Subjective"
    assert sents[2]["section"] == "Plan"


def test_chunk_source_text_overlapping_windows():
    words = [f"word{i}" for i in range(600)]
    text = " ".join(words)
    chunks = chunk_source_text(text, window_words=280, stride_words=140)
    assert len(chunks) == 4
    assert chunks[0]["start_word"] == 0
    assert chunks[0]["end_word"] == 280
    assert chunks[1]["start_word"] == 140
    assert chunks[-1]["end_word"] == 600


def test_compute_input_stats_truncation_flag():
    short_stats = compute_input_stats("Doctor: Hi.\nPatient: Hello.", max_length=1024)
    assert short_stats["was_truncated"] is False
    assert short_stats["turn_count"] == 2

    long_text = " ".join(["clinical"] * 1200)
    long_stats = compute_input_stats(long_text, max_length=1024)
    assert long_stats["was_truncated"] is True


def test_build_evidence_windows_dialogue_pairs():
    from src.preprocessing import build_evidence_windows

    dialogue = (
        "Doctor: Any allergies?\n"
        "Patient: No known drug allergies.\n"
        "Doctor: What brings you in?\n"
        "Patient: Blurry vision in my right eye."
    )
    windows = build_evidence_windows(dialogue)
    # 4 single turns + 3 adjacent Q&A pairs = 7 windows
    assert len(windows) == 7
    assert any("Any allergies?" in str(w["text"]) and "No known drug allergies." in str(w["text"]) for w in windows)
