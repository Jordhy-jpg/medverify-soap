"""Auto-populate benchmark tables, decoding ablations, and qualitative error examples
in docs/final_report.md from synced Colab artifacts in artifacts_from_colab/.

Usage:
    uv run python scripts/populate_report.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts_from_colab"
REPORT_PATH = PROJECT_ROOT / "docs" / "final_report.md"


def replace_block(text: str, marker: str, new_body: str) -> str:
    start_tag = f"<!-- {marker}_START -->"
    end_tag = f"<!-- {marker}_END -->"
    pattern = re.compile(
        re.escape(start_tag) + r".*?" + re.escape(end_tag),
        flags=re.DOTALL,
    )
    replacement = f"{start_tag}\n{new_body.strip()}\n{end_tag}"
    if not pattern.search(text):
        raise ValueError(f"Marker block {marker} not found in {REPORT_PATH}")
    return pattern.sub(lambda _: replacement, text, count=1)


def format_pct(val) -> str:
    if pd.isna(val):
        return "—"
    return f"{float(val) * 100:.1f}%"


def format_f4(val) -> str:
    if pd.isna(val):
        return "—"
    return f"{float(val):.4f}"


def build_main_benchmark_table(exp_df: pd.DataFrame) -> str:
    val_df = exp_df[exp_df["phase"].isin(["baseline", "finetune"])].copy()
    lines = [
        "| Phase | Model / Setup | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | NLI Entail % | NLI Faithfulness | NLI Contra % | Composite | Targets Met |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in val_df.iterrows():
        met = "Yes" if bool(r.get("meets_targets", False)) else "No"
        lines.append(
            f"| {r['phase'].title()} | {r['label']} | {format_f4(r['rouge1'])} | "
            f"{format_f4(r['rouge2'])} | {format_f4(r['rougeL'])} | {format_f4(r['bertscore_f1'])} | "
            f"{format_pct(r['nli_entailment_rate'])} | {format_pct(r['nli_faithfulness'])} | "
            f"{format_pct(r['nli_contradiction_rate'])} | {format_f4(r['composite_score'])} | {met} |"
        )
    return "\n".join(lines)


def build_decoding_table(dec_df: pd.DataFrame) -> str:
    lines = [
        "| Decoding Strategy | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | NLI Entail % | NLI Faithfulness | NLI Contra % | Latency (s/doc) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in dec_df.iterrows():
        lines.append(
            f"| {r['decoding']} | {format_f4(r['rouge1'])} | {format_f4(r['rouge2'])} | "
            f"{format_f4(r['rougeL'])} | {format_f4(r['bertscore_f1'])} | "
            f"{format_pct(r['nli_entailment_rate'])} | {format_pct(r['nli_faithfulness'])} | "
            f"{format_pct(r['nli_contradiction_rate'])} | {r.get('latency_s', '—')} |"
        )
    return "\n".join(lines)


def build_qualitative_section(preds_bundle: dict) -> str:
    preds = preds_bundle.get("predictions", [])
    if not preds:
        return "_No test predictions available yet._"

    # Find one high-faithfulness example and one example with a flagged contradiction
    clean_ex = None
    flagged_ex = None
    for item in preds:
        sf = item.get("sentence_factuality", [])
        if not sf:
            continue
        contras = [s for s in sf if s["status"] == "contradicted"]
        supported = [s for s in sf if s["status"] == "supported"]
        if clean_ex is None and not contras and len(supported) >= 3:
            clean_ex = item
        if flagged_ex is None and len(contras) >= 1:
            flagged_ex = item
        if clean_ex and flagged_ex:
            break

    blocks = []
    if clean_ex:
        blocks.append(
            f"**Case A — High-Fidelity Clinical SOAP Summary (Test Index #{clean_ex['index']}):**\n"
            f"- Generated SOAP excerpt: *\"{clean_ex['generated_soap'][:380].replace(chr(10), ' ')}...\"*\n"
            f"- All {len(clean_ex['sentence_factuality'])} sentences were verified with zero contradictions."
        )
    if flagged_ex:
        bad = next(s for s in flagged_ex["sentence_factuality"] if s["status"] == "contradicted")
        blocks.append(
            f"**Case B — Flagged Clinical Hallucination / Contradiction (Test Index #{flagged_ex['index']}):**\n"
            f"- Flagged sentence: *\"{bad['sentence']}\"*\n"
            f"- NLI scores: `P(Entail) = {bad['entail_prob']}`, `P(Contradict) = {bad['contra_prob']}`, "
            f"`Faithfulness = {bad['faithfulness']}`.\n"
            f"- Demonstrates why surface overlap (ROUGE) alone is insufficient and sentence-level NLI auditing "
            f"is necessary to protect clinical accuracy."
        )
    return "\n\n".join(blocks)


def main() -> int:
    exp_csv = ARTIFACTS_DIR / "experiments_summary.csv"
    dec_csv = ARTIFACTS_DIR / "decoding_comparison.csv"
    preds_json = ARTIFACTS_DIR / "test_predictions_best.json"

    if not exp_csv.exists():
        print(
            f"Missing {exp_csv}. Download the Colab artifacts from "
            "https://drive.google.com/drive/folders/1Zg4i-N917264E7sDTJffAn91rBGSo0nE "
            "into artifacts_from_colab/."
        )
        return 1

    report_text = REPORT_PATH.read_text(encoding="utf-8")
    exp_df = pd.read_csv(exp_csv)
    report_text = replace_block(report_text, "BENCHMARK_TABLE", build_main_benchmark_table(exp_df))

    if dec_csv.exists():
        dec_df = pd.read_csv(dec_csv)
        report_text = replace_block(report_text, "DECODING_TABLE", build_decoding_table(dec_df))

    if preds_json.exists():
        bundle = json.loads(preds_json.read_text(encoding="utf-8"))
        report_text = replace_block(report_text, "QUALITATIVE_CASES", build_qualitative_section(bundle))

    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(f"Successfully updated {REPORT_PATH} with live Colab benchmark tables!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
