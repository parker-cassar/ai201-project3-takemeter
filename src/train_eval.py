#!/usr/bin/env python3
"""
TakeMeter training + evaluation pipeline (Colab Sections 1-6, local/MPS/CPU).

Usage:
  .venv/bin/python src/train_eval.py --data data/dataset.csv
  GROQ_API_KEY=... .venv/bin/python src/train_eval.py --skip-train  # baseline only
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from datasets import Dataset
from dotenv import load_dotenv
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

LABEL2ID = {"build_log": 0, "advice": 1, "showcase": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128
SEED = 42


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_and_split(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].str.strip()
    df = df[df["label"].isin(LABEL2ID)]
    df = df.drop_duplicates(subset=["text"])

    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=SEED, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"]
    )
    print(f"Split sizes — train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")
    print("Train label distribution:\n", train_df["label"].value_counts())
    return train_df, val_df, test_df


def tokenize_df(df: pd.DataFrame, tokenizer) -> Dataset:
    ds = Dataset.from_pandas(df[["text", "label"]].reset_index(drop=True))
    ds = ds.map(lambda x: {"labels": LABEL2ID[x["label"]]})
    ds = ds.map(
        lambda x: tokenizer(
            x["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
        ),
        batched=True,
    )
    ds = ds.remove_columns(["text", "label"])
    ds.set_format("torch")
    return ds


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def train_model(train_ds, val_ds, output_dir: Path) -> Path:
    device = get_device()
    print(f"Training on device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABEL2ID), id2label=ID2LABEL, label2id=LABEL2ID
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=5,
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=10,
        seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    best_path = output_dir / "model"
    trainer.save_model(str(best_path))
    tokenizer.save_pretrained(str(best_path))
    return best_path


def evaluate_model(model_path: Path, test_df: pd.DataFrame, tokenizer) -> dict:
    device = get_device()
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    model.to(device)
    model.eval()

    texts = test_df["text"].tolist()
    true_labels = test_df["label"].tolist()
    preds = []
    confidences = []

    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
            probs = torch.softmax(out.logits, dim=-1)[0]
            pred_id = int(probs.argmax())
            preds.append(ID2LABEL[pred_id])
            confidences.append(float(probs[pred_id]))

    report = classification_report(
        true_labels, preds, labels=list(LABEL2ID.keys()), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(true_labels, preds, labels=list(LABEL2ID.keys()))

    sample_rows = []
    for i in range(min(5, len(texts))):
        sample_rows.append(
            {
                "text": texts[i][:200],
                "true_label": true_labels[i],
                "predicted_label": preds[i],
                "confidence": round(confidences[i], 3),
                "correct": true_labels[i] == preds[i],
            }
        )

    wrong = [
        {
            "text": texts[i],
            "true_label": true_labels[i],
            "predicted_label": preds[i],
            "confidence": round(confidences[i], 3),
        }
        for i in range(len(texts))
        if true_labels[i] != preds[i]
    ]

    return {
        "accuracy": accuracy_score(true_labels, preds),
        "macro_f1": f1_score(true_labels, preds, average="macro", zero_division=0),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "labels": list(LABEL2ID.keys()),
        "sample_classifications": sample_rows,
        "wrong_predictions": wrong,
        "all_predictions": [
            {"text": t, "true": tl, "pred": p, "conf": c}
            for t, tl, p, c in zip(texts, true_labels, preds, confidences)
        ],
    }


def plot_confusion_matrix(cm: list, labels: list, out_path: Path) -> None:
    arr = np.array(cm)
    plt.figure(figsize=(8, 6))
    sns.heatmap(arr, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("TakeMeter Fine-tuned Model — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


BASELINE_PROMPT = """You classify r/Itasha Reddit posts/comments into exactly ONE label.

Labels:
- build_log: Documents a specific itasha project with concrete details (materials, shop, cost, timeline, design process, or install steps).
- advice: Gives actionable guidance to someone planning, buying, or installing a wrap or decal. Also includes opinions and reactions that arise within advice/discussion threads.
- showcase: Primarily shares a finished or spotted itasha, expresses admiration, reacts to a build aesthetically, or makes casual comments with no technical content.

Decision rules:
- showcase vs build_log: if project specs/process dominate, build_log; if sharing the result or reacting to a build dominates, showcase.
- advice vs showcase: if there is any actionable guidance or discussion about planning/buying/installing, advice; if it is purely a reaction or compliment, showcase.

Respond with ONLY the label name (build_log, advice, or showcase). No other text.

Post:
{text}

Label:"""


def parse_baseline_label(response: str) -> str | None:
    text = response.strip().lower()
    for lbl in LABEL2ID:
        if lbl in text:
            return lbl
    return None


def run_groq_baseline(test_df: pd.DataFrame) -> dict:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set — add to .env or environment")

    from groq import Groq

    client = Groq(api_key=api_key)
    texts = test_df["text"].tolist()
    true_labels = test_df["label"].tolist()
    preds: list[str | None] = []
    raw_responses = []

    for i, text in enumerate(texts):
        prompt = BASELINE_PROMPT.format(text=text[:800])
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=16,
                )
                content = resp.choices[0].message.content or ""
                raw_responses.append(content)
                preds.append(parse_baseline_label(content))
                break
            except Exception as e:
                if attempt == 2:
                    raw_responses.append(f"ERROR: {e}")
                    preds.append(None)
                time.sleep(2 ** attempt)
        if (i + 1) % 10 == 0:
            print(f"  Baseline: {i + 1}/{len(texts)}")
        time.sleep(0.3)

    parseable = [p for p in preds if p is not None]
    parse_fail_rate = 1 - len(parseable) / len(preds)
    print(f"Baseline parse failure rate: {parse_fail_rate:.1%}")

    # Fill unparseable with showcase fallback for metric computation (flagged)
    filled_preds = [p if p else "showcase" for p in preds]
    report = classification_report(
        true_labels, filled_preds, labels=list(LABEL2ID.keys()), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(true_labels, filled_preds, labels=list(LABEL2ID.keys()))

    return {
        "model": "llama-3.3-70b-versatile (Groq zero-shot)",
        "accuracy": accuracy_score(true_labels, filled_preds),
        "macro_f1": f1_score(true_labels, filled_preds, average="macro", zero_division=0),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "labels": list(LABEL2ID.keys()),
        "parse_failure_rate": parse_fail_rate,
        "raw_responses_sample": raw_responses[:5],
    }


def run_heuristic_baseline(test_df: pd.DataFrame) -> dict:
    """Fallback baseline when GROQ_API_KEY unavailable (for local dev only)."""
    from label_data import label_text

    texts = test_df["text"].tolist()
    true_labels = test_df["label"].tolist()
    preds = [label_text(t)[0] for t in texts]
    report = classification_report(
        true_labels, preds, labels=list(LABEL2ID.keys()), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(true_labels, preds, labels=list(LABEL2ID.keys()))
    return {
        "model": "heuristic-zero-shot-fallback (NOT Groq — set GROQ_API_KEY for real baseline)",
        "accuracy": accuracy_score(true_labels, preds),
        "macro_f1": f1_score(true_labels, preds, average="macro", zero_division=0),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "labels": list(LABEL2ID.keys()),
        "parse_failure_rate": 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "dataset.csv"))
    parser.add_argument("--output", default=str(ROOT / "outputs"))
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--force-heuristic-baseline", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = load_and_split(Path(args.data))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    finetuned_results = None
    model_path = out_dir / "model"

    if not args.skip_train:
        train_ds = tokenize_df(train_df, tokenizer)
        val_ds = tokenize_df(val_df, tokenizer)
        model_path = train_model(train_ds, val_ds, out_dir)
        finetuned_results = evaluate_model(model_path, test_df, tokenizer)
        finetuned_results["model"] = MODEL_NAME + " (fine-tuned)"
        plot_confusion_matrix(
            finetuned_results["confusion_matrix"],
            finetuned_results["labels"],
            ROOT / "confusion_matrix.png",
        )
        print("\nFine-tuned test accuracy:", finetuned_results["accuracy"])
        print("Fine-tuned test macro-F1:", finetuned_results["macro_f1"])
    elif model_path.exists():
        finetuned_results = evaluate_model(model_path, test_df, tokenizer)
        finetuned_results["model"] = MODEL_NAME + " (fine-tuned)"
    else:
        raise FileNotFoundError("No trained model found; run without --skip-train")

    baseline_results = None
    if not args.skip_baseline:
        try:
            if args.force_heuristic_baseline or not os.environ.get("GROQ_API_KEY"):
                if not args.force_heuristic_baseline and not os.environ.get("GROQ_API_KEY"):
                    print("WARNING: GROQ_API_KEY not set — using heuristic fallback baseline.")
                    print("Set GROQ_API_KEY in .env and re-run for real Groq baseline.")
                import sys
                sys.path.insert(0, str(Path(__file__).parent))
                baseline_results = run_heuristic_baseline(test_df)
            else:
                baseline_results = run_groq_baseline(test_df)
        except Exception as e:
            print(f"Baseline failed: {e}")
            import sys
            sys.path.insert(0, str(Path(__file__).parent))
            baseline_results = run_heuristic_baseline(test_df)

    # Trim large fields for JSON export
    export_finetuned = {k: v for k, v in finetuned_results.items() if k != "all_predictions"}
    export = {
        "finetuned": export_finetuned,
        "baseline": baseline_results,
        "comparison": {
            "finetuned_accuracy": finetuned_results["accuracy"],
            "baseline_accuracy": baseline_results["accuracy"] if baseline_results else None,
            "finetuned_macro_f1": finetuned_results["macro_f1"],
            "baseline_macro_f1": baseline_results["macro_f1"] if baseline_results else None,
        },
        "hyperparameters": {
            "base_model": MODEL_NAME,
            "epochs": 5,
            "learning_rate": 2e-5,
            "batch_size": 16,
            "max_length": MAX_LEN,
            "key_decision": "5 epochs with load_best_model_at_end on validation macro-F1 (default 3 epochs risks underfitting on 200-example subjective task)",
        },
    }

    results_path = ROOT / "evaluation_results.json"
    results_path.write_text(json.dumps(export, indent=2), encoding="utf-8")
    print(f"\nSaved {results_path}")


if __name__ == "__main__":
    main()
