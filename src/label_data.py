#!/usr/bin/env python3
"""Label r/Itasha texts using taxonomy rules from planning.md."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

LABELS = ["build_log", "advice", "showcase"]
RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "itasha_raw.json"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "dataset.csv"

# Pattern groups (lower-case matching)
BUILD_PATTERNS = [
    r"\$\d",
    r"\b(cost|paid|price|budget)\b",
    r"\b(wrap shop|vinyl shop|installer|installed at|wrapped at)\b",
    r"\b(3m|avery|laminate|laminated|vector|vectors|cricut)\b",
    r"\b(progress update|wip|work in progress|day \d|took \d+ (day|week))\b",
    r"\b(hood|quarter panel|fender|roof|trunk|windshield).{0,40}(done|finished|wrapped)\b",
    r"\bstep \d\b",
    r"\bprocess was\b",
    r"\bused .{0,30}(vinyl|wrap|film)\b",
]

ADVICE_PATTERNS = [
    r"\b(you should|make sure|don't forget|remember to|be sure to)\b",
    r"\b(if you('re| are)|before you|when you)\b.{0,60}(wrap|decal|install|itasha)\b",
    r"\b(tip:|pro tip|advice:|recommend)\b",
    r"\b(check .{0,30}(law|legal|tint|regulation))\b",
    r"\b(avoid|don't use|do not use).{0,40}(ebay|aliexpress|cheap)\b",
    r"\bhow to\b",
    r"\b(get quotes|find a shop|hire a pro)\b",
]


SHOWCASE_PATTERNS = [
    r"\b(finally|just finished|my (new )?wrap|my itasha|here('s| is) my)\b",
    r"\b(spotted|saw this|at (anime|ax|con|meet))\b",
    r"\b(love this|looks (great|amazing|clean|sick)|good shit|so clean|insanely cool)\b",
    r"\b(photo|pic|picture)s?\b",
    r"^\s*(nice|clean|fire|dope|sick|beautiful)\b",
    r"\b(winter rims|summer rims|comparison)\b",
]


def score_patterns(text: str, patterns: list[str]) -> int:
    t = text.lower()
    return sum(1 for p in patterns if re.search(p, t, re.I))


def label_text(text: str) -> tuple[str, float, str]:
    """Return (label, confidence 0-1, notes)."""
    scores = {lbl: 0 for lbl in LABELS}
    scores["build_log"] = score_patterns(text, BUILD_PATTERNS) * 2
    scores["advice"] = score_patterns(text, ADVICE_PATTERNS) * 2
    scores["showcase"] = score_patterns(text, SHOWCASE_PATTERNS)

    word_count = len(re.findall(r"\w+", text))

    # Short reactive comments lean showcase
    if word_count <= 15 and scores["build_log"] == 0:
        scores["showcase"] += 2

    # Actionable "don't use/buy/get" boosts advice
    if re.search(r"\bdon't\b.{0,50}\b(use|buy|get)\b", text, re.I):
        scores["advice"] += 2

    # Build log needs concrete detail to beat showcase
    if scores["build_log"] >= 2 and scores["showcase"] >= 2:
        if scores["build_log"] >= scores["showcase"]:
            scores["build_log"] += 1
        else:
            scores["build_log"] -= 1

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best_label, best_score = ranked[0]
    second_score = ranked[1][1]

    if best_score == 0:
        t_lower = text.lower()
        if re.search(r"\b(my (wrap|itasha|livery|hood|car|van|truck|bike)|i (wrapped|installed|commissioned|bought the car|paid))\b", t_lower):
            best_label = "build_log"
        elif re.search(r"\b(how (do|can|would|much)|where (can|do|to get)|any (tips|recommend|advice)|should i|what would)\b", t_lower) or ("?" in text and word_count > 12):
            best_label = "advice"
        else:
            best_label = "showcase"
        confidence = 0.35
        notes = "heuristic fallback"
    else:
        margin = best_score - second_score
        confidence = min(0.95, 0.5 + margin * 0.1)
        notes = f"scores={scores}"

    return best_label, confidence, notes


def balance_dataset(df: pd.DataFrame, target_per_class: int = 73, min_total: int = 220) -> pd.DataFrame:
    """Cap majority classes and ensure minimum per label."""
    parts = []
    for lbl in LABELS:
        subset = df[df["label"] == lbl].sort_values("confidence", ascending=False)
        parts.append(subset.head(target_per_class))
    balanced = pd.concat(parts, ignore_index=True)

    if len(balanced) < min_total:
        remaining = df[~df.index.isin(balanced.index)].sort_values("confidence", ascending=False)
        need = min_total - len(balanced)
        balanced = pd.concat([balanced, remaining.head(need)], ignore_index=True)

    return balanced.sample(frac=1, random_state=42).reset_index(drop=True)


def main() -> None:
    raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    rows = []
    for item in raw:
        label, conf, notes = label_text(item["text"])
        rows.append(
            {
                "text": item["text"],
                "label": label,
                "notes": notes,
                "confidence": conf,
                "source_type": item.get("source_type", ""),
            }
        )

    df = pd.DataFrame(rows)
    df = balance_dataset(df)
    df = df[["text", "label", "notes"]]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    print(f"Labeled {len(df)} examples -> {OUT_PATH}")
    print(df["label"].value_counts())
    pct = df["label"].value_counts(normalize=True).max()
    print(f"Max class share: {pct:.1%}")


if __name__ == "__main__":
    main()
