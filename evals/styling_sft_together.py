"""Fine-tune a styling model on Together.ai (supervised LoRA).

    python styling_sft_together.py            # upload + validate only (free)
    python styling_sft_together.py --launch   # also create the fine-tune job (costs money)

Data: data/styling_sft.jsonl (319 anti-slop pairs, eval-disjoint), the same
chat-messages JSONL the Fireworks path used. Together accepted it unchanged
("dataset_format": "conversation", valid). Key: $TOGETHER_API_KEY or the app key
file. Uses plain REST (no SDK) so there is nothing extra to install.

After the job finishes, the model is served as `<your-org>/<base>-<suffix>-<id>`;
point TOGETHER_MODEL at it (or pass it to ab_report.py / styling_headtohead.py).
Dedicated endpoints may be required to serve a LoRA adapter; check the model page.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import requests

API = "https://api.together.xyz/v1"
BASE_MODEL = os.environ.get("TOGETHER_BASE_MODEL", "Qwen/Qwen3.5-9B")
SFT_PATH = "data/styling_sft.jsonl"


def _key():
    k = os.environ.get("TOGETHER_API_KEY", "").strip()
    if k:
        return k
    return (Path.home() / "Library/Application Support/Screamer/together.key").read_text().strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", action="store_true", help="create the fine-tune job (billable)")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()
    h = {"Authorization": f"Bearer {_key()}"}

    with open(SFT_PATH, "rb") as f:
        r = requests.post(
            f"{API}/files/upload", headers=h, timeout=120,
            data={"purpose": "fine-tune", "file_name": "screamer-antislop.jsonl", "file_type": "jsonl"},
            files={"file": f},
        )
    r.raise_for_status()
    fid = r.json()["id"]
    print("uploaded", fid)

    # Processing is async: LineCount is 0 and processing_status PENDING/QUEUED at first.
    for _ in range(30):
        info = requests.get(f"{API}/files/{fid}", headers=h, timeout=30).json()
        if info.get("processing_status") == "COMPLETED":
            break
        time.sleep(2)
    rep = info.get("validation_report", {})
    print("validation:", rep.get("dataset_format"), "lines", rep.get("nlines"), "valid", rep.get("valid"))
    if not rep.get("valid"):
        sys.exit("dataset failed validation")
    if not args.launch:
        print("dry run: pass --launch to create the job")
        return

    r = requests.post(
        f"{API}/fine-tunes", headers=h, timeout=60,
        json={"model": args.model, "training_file": fid, "n_epochs": args.epochs,
              "lora": True, "suffix": "screamer-antislop"},
    )
    r.raise_for_status()
    print("launched fine-tune job:", r.json().get("id"))


if __name__ == "__main__":
    main()
