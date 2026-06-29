#!/usr/bin/env python3
"""Classify a single r/Itasha-style post with the fine-tuned TakeMeter model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "outputs" / "model"
ID2LABEL = {0: "build_log", 1: "advice", 2: "showcase"}


def classify(text: str) -> tuple[str, float]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_PATH))
    model.to(device)
    model.eval()

    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
    pred_id = int(probs.argmax())
    return ID2LABEL[pred_id], float(probs[pred_id])


def main() -> None:
    parser = argparse.ArgumentParser(description="TakeMeter classifier")
    parser.add_argument("text", nargs="?", help="Post text to classify")
    parser.add_argument("--file", help="Read text from file")
    args = parser.parse_args()

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        text = sys.stdin.read()

    if not text.strip():
        print("No input text provided.", file=sys.stderr)
        sys.exit(1)

    label, conf = classify(text.strip())
    print(f"Label:      {label}")
    print(f"Confidence: {conf:.1%}")


if __name__ == "__main__":
    main()
