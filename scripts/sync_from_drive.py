"""Sync trained checkpoints, benchmark CSVs, and plots from Google Drive (DeepLearningSummariser/).

Requires the `gdrive` CLI to be on PATH and authenticated.
Usage:
    uv run python scripts/sync_from_drive.py                  # sync all metrics, plots, predictions & best_model
    uv run python scripts/sync_from_drive.py --skip-weights   # sync only CSVs/JSONs/plots (fast)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "artifacts_from_colab"
FOLDER_NAME = "DeepLearningSummariser"


def run_gdrive(args: List[str]) -> str:
    cmd = ["gdrive"] + args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDERR: {proc.stderr.strip()}")
    return proc.stdout


def find_drive_folder(name: str) -> str | None:
    raw = run_gdrive(["readonly", "search", "--name-contains", name, "--json"])
    items: List[Dict[str, Any]] = json.loads(raw) if raw.strip() else []
    for item in items:
        if (
            item.get("name") == name
            and item.get("mimeType") == "application/vnd.google-apps.folder"
        ):
            return item["id"]
    return None


def list_folder(folder_id: str) -> List[Dict[str, Any]]:
    raw = run_gdrive(["readonly", "ls", folder_id, "--json"])
    return json.loads(raw) if raw.strip() else []


def download_recursive(folder_id: str, dest: Path, skip_weights: bool = False) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    items = list_folder(folder_id)
    count = 0
    for item in items:
        name = item["name"]
        mime = item.get("mimeType", "")
        item_id = item["id"]

        if mime == "application/vnd.google-apps.folder":
            if name == "best_model_v1_bart_base":
                print(f"Skipping backup folder '{name}/'")
                continue
            if skip_weights and name == "best_model":
                print(f"Skipping folder '{name}/' (--skip-weights)")
                continue
            count += download_recursive(item_id, dest / name, skip_weights=skip_weights)
        else:
            if name.endswith(".tar.gz"):
                print(f"Skipping archive '{name}'")
                continue
            out_path = dest / name
            print(f"Downloading {out_path.relative_to(PROJECT_ROOT)} ...")
            run_gdrive(["readonly", "download", item_id, "--out", str(out_path)])
            count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync Colab outputs from Google Drive.")
    parser.add_argument(
        "--skip-weights",
        action="store_true",
        help="Skip downloading the best_model/ weights directory for a fast metrics-only sync.",
    )
    args = parser.parse_args()

    folder_id = find_drive_folder(FOLDER_NAME)
    if not folder_id:
        print(
            f"Folder '{FOLDER_NAME}' not found on Google Drive yet. "
            "Make sure the Colab notebook has mounted Drive and run Cell 1."
        )
        return 1

    print(f"Found Drive folder '{FOLDER_NAME}' (ID: {folder_id})")
    downloaded = download_recursive(folder_id, OUT_DIR, skip_weights=args.skip_weights)
    print(f"\nSynced {downloaded} file(s) into {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
