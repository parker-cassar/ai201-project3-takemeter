#!/usr/bin/env python3
"""Collect public r/Itasha posts and comments via PullPush API."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
SUBREDDIT = "Itasha"
USER_AGENT = "TakeMeter/1.0 (AI201 educational project)"


def fetch_paginated(endpoint: str, subreddit: str, max_items: int = 800) -> list[dict]:
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    items: list[dict] = []
    before: int | None = None

    while len(items) < max_items:
        params: dict = {"subreddit": subreddit, "size": 100, "sort": "desc"}
        if before is not None:
            params["before"] = before
        resp = session.get(f"https://api.pullpush.io/reddit/search/{endpoint}/", params=params, timeout=60)
        resp.raise_for_status()
        batch = resp.json().get("data") or []
        if not batch:
            break
        items.extend(batch)
        before = batch[-1]["created_utc"]
        print(f"  {endpoint}: {len(items)} collected")
        time.sleep(1.2)

    return items[:max_items]


def submission_text(item: dict) -> str:
    title = (item.get("title") or "").strip()
    body = (item.get("selftext") or "").strip()
    if body in ("", "[removed]", "[deleted]"):
        return title
    return f"{title}\n\n{body}".strip()


def comment_text(item: dict) -> str:
    return (item.get("body") or "").strip()


def is_usable(text: str) -> bool:
    if not text or text in ("[removed]", "[deleted]"):
        return False
    if text.startswith("http") and " " not in text[:80]:
        return False
    words = re.findall(r"\w+", text)
    return len(words) >= 5


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Fetching submissions...")
    submissions = fetch_paginated("submission", SUBREDDIT, max_items=300)
    print("Fetching comments...")
    comments = fetch_paginated("comment", SUBREDDIT, max_items=700)

    records = []
    for item in submissions:
        text = submission_text(item)
        if is_usable(text):
            records.append(
                {
                    "id": f"sub_{item.get('id', len(records))}",
                    "text": text,
                    "source_type": "submission",
                    "permalink": item.get("permalink", ""),
                }
            )

    for item in comments:
        text = comment_text(item)
        if is_usable(text):
            records.append(
                {
                    "id": f"com_{item.get('id', len(records))}",
                    "text": text,
                    "source_type": "comment",
                    "permalink": item.get("permalink", ""),
                }
            )

    # Deduplicate by normalized text
    seen: set[str] = set()
    unique = []
    for r in records:
        key = re.sub(r"\s+", " ", r["text"].lower())[:200]
        if key not in seen:
            seen.add(key)
            unique.append(r)

    out_path = RAW_DIR / "itasha_raw.json"
    out_path.write_text(json.dumps(unique, indent=2), encoding="utf-8")
    print(f"Saved {len(unique)} usable texts to {out_path}")


if __name__ == "__main__":
    main()
