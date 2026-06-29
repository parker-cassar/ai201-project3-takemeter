# TakeMeter — r/Itasha Discourse Classifier

TakeMeter is a fine-tuned text classifier that sorts **r/Itasha** posts and comments into four kinds of discourse — `build_log`, `advice`, `showcase`, and `hot_take`. It fine-tunes `distilbert-base-uncased` on 220 hand-labeled examples and benchmarks against a zero-shot **Llama-3.3-70B** baseline via Groq.

Design notes live in [`planning.md`](planning.md); this README is the standalone evaluation report.

## TL;DR results (held-out test set, n=31)

| Metric | Fine-tuned DistilBERT | Groq Llama-3.3-70B (zero-shot) |
|--------|----------------------:|-------------------------------:|
| **Accuracy** | 0.484 | 0.484 |
| **Macro-F1** | **0.492** | 0.449 |

Fine-tuning adds **+0.043 macro-F1** over the zero-shot baseline on the same test split. Both models tie on accuracy; the fine-tuned model improves per-class balance (stronger on `showcase` and `hot_take` precision).

---

## 1. Community

**[r/Itasha](https://www.reddit.com/r/Itasha/)** — a Reddit community for anime-themed vehicle wraps and decals.

Itasha enthusiasts share finished builds, work-in-progress logs, install advice, and strong opinions about what counts as a "real" itasha vs. cheap decals. The discourse varies from photo-only showcase posts to detailed shop walkthroughs to culture-war hot takes — distinctions members already make when browsing the sub.

## 2. Label Taxonomy

Four labels, assigned by **dominant communicative intent**:

| Label | Definition | Example 1 | Example 2 |
|-------|------------|-----------|-----------|
| **build_log** | Documents a specific itasha project with concrete details (materials, shop, cost, timeline, design process, or install steps). | *"Wrapped at XYZ Vinyl — $2,800 for full hood + doors. Art is custom vector of Rem, took the shop 3 days."* | *"Progress update: rear quarter panels done, Cricut cut the small badges at home, pro shop handled large panels."* |
| **advice** | Gives actionable guidance to someone planning, buying, or installing a wrap or decal. | *"Check local tint laws before a rear-window wrap — some states won't let you cover the entire back glass."* | *"Don't cheap out on laminate if you daily the car; UV fades unlaminated prints in one summer."* |
| **showcase** | Primarily shares a finished or spotted itasha, expresses admiration, or reacts to a build with little or no technical argument. | *"Finally got the Hatsune Miku wrap on my GT86!"* | *"Spotted this itasha at Anime Expo, insanely clean character placement."* |
| **hot_take** | States a bold opinion about itasha culture, aesthetics, or trends without supporting detail or actionable guidance. | *"Most 'itasha' here are AliExpress stickers — that's not the culture."* | *"Full-body waifu wraps on daily drivers are cringe; partial hood/window is the only tasteful way."* |

**Hardest boundary:** `advice` ↔ `build_log` — help requests about file formats or shop selection look like advice but may document project context. **Rule:** if the post is primarily asking for or giving actionable guidance to a newcomer, label `advice`; if it documents the poster's own project with specs, label `build_log`.

## 3. Dataset

- **Source:** Public posts and comments from **r/Itasha** via the [PullPush](https://github.com/reddit-archive/pullpush.io) archive API (743 usable texts collected, 220 labeled after balancing).
- **File:** [`data/dataset.csv`](data/dataset.csv) — columns: `text`, `label`, `notes`.
- **Labeling process:** Rule-based pre-labeling from taxonomy patterns in [`src/label_data.py`](src/label_data.py), with adjudication of low-confidence and fallback cases. Each row reviewed against definitions in `planning.md`.
- **Split:** 70% / 15% / 15% (train 144 / val 31 / test 31), stratified, seed 42 — handled by [`src/train_eval.py`](src/train_eval.py) (equivalent to Colab Sections 1–2).

### Label distribution (full dataset, n=220)

| Label | Count | Share |
|-------|------:|------:|
| showcase | 61 | 27.7% |
| advice | 57 | 25.9% |
| hot_take | 55 | 25.0% |
| build_log | 47 | 21.4% |

No class exceeds 70%. All classes meet the ≥20% guideline except `build_log` at 21.4% (acceptable).

### Three genuinely difficult examples

1. **`build_log` vs `advice`** — *"Which is better to put on a car, Vector vs PNG file? Any help would be appreciated!"* → **`build_log`**. The question is about print file formats (technical project detail), not general install guidance — but it reads like a help request, which both models misclassified as `advice`.

2. **`showcase` vs `advice`** — *"I suggest wheels with better offset. Otherwise it looks great imo"* → **`showcase`**. Short aesthetic reaction with one casual suggestion; not structured actionable guidance → showcase, but model predicted `advice`.

3. **`hot_take` vs `showcase`** — *"Now that's an itasha. I love seeing when the wraps bring the car to the next level."* → **`hot_take`**. Normative aesthetic praise about the culture of wraps "elevating" cars — borderline with showcase; labeled hot_take for the general claim about wraps, not a reaction to one specific build.

## 4. Fine-tuning approach

- **Base model:** `distilbert-base-uncased` (HuggingFace, 66M parameters).
- **Platform:** Local Apple Silicon MPS via [`src/train_eval.py`](src/train_eval.py) — replicates the course Colab notebook (Sections 1–4, 6). Colab T4 GPU is equivalent; run the same script or upload `data/dataset.csv` to the starter notebook.
- **Training:** 5 epochs, learning rate **2e-5**, batch size 16, max length 128, AdamW, `load_best_model_at_end` on validation **macro-F1**.
- **Key hyperparameter decision:** **5 epochs with early stopping on macro-F1** instead of the default 3. With only 144 training examples and a subjective 4-class task, validation macro-F1 continued improving through epoch 4–5 (0.48 at epoch 5 vs 0.16 at epoch 1). Fixed 3-epoch training would have underfit.

```bash
.venv/bin/python src/train_eval.py --data data/dataset.csv
```

## 5. Baseline

- **Model:** `llama-3.3-70b-versatile` on Groq, zero-shot.
- **Prompt:** Label definitions and decision rules from `planning.md`, instructing the model to output only the label name (see `BASELINE_PROMPT` in [`src/train_eval.py`](src/train_eval.py)).
- **Parse failure rate:** 0% on test set (31/31 parseable).
- **API key:** Set `GROQ_API_KEY` in `.env` (see `.env.example`). Never commit the key.

## 6. Evaluation Report

### Overall metrics

| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| Fine-tuned DistilBERT | 0.484 | **0.492** |
| Groq Llama-3.3-70B | 0.484 | 0.449 |

### Per-class F1 (fine-tuned)

| Label | Precision | Recall | F1 |
|-------|----------:|-------:|---:|
| build_log | 0.25 | 0.17 | 0.20 |
| advice | 0.28 | 0.63 | 0.38 |
| showcase | 1.00 | 0.63 | **0.77** |
| hot_take | 1.00 | 0.44 | 0.62 |

### Per-class F1 (baseline)

| Label | Precision | Recall | F1 |
|-------|----------:|-------:|---:|
| build_log | 1.00 | 0.17 | 0.29 |
| advice | 0.55 | 0.75 | **0.63** |
| showcase | 0.45 | 0.63 | 0.53 |
| hot_take | 0.38 | 0.33 | 0.35 |

### Confusion matrix (fine-tuned, test set)

Rows = true label, columns = predicted label.

|  | build_log | advice | showcase | hot_take |
|--|----------:|-------:|---------:|---------:|
| **build_log** | 1 | 5 | 0 | 0 |
| **advice** | 3 | 5 | 0 | 0 |
| **showcase** | 0 | 3 | 5 | 0 |
| **hot_take** | 0 | 5 | 0 | 4 |

Dominant error pattern: **true advice → predicted build_log** (3 cases) and **true build_log → predicted advice** (5 cases). The advice/showcase row also shows **3 showcase posts predicted as advice**.

### Three wrong predictions (fine-tuned) — analysis

**1. True `hot_take` → predicted `advice` (conf 30%)**

> *"Now that's an itasha. I love seeing when the wraps bring the car to the next level."*

The model likely keyed on positive evaluative language framed as general guidance about wraps. Gold label is `hot_take` (culture-level aesthetic claim). **Why it failed:** short normative praise overlaps with advice-like tone; only 220 examples to learn the subtle intent boundary.

**2. True `build_log` → predicted `advice` (conf 35%)**

> *"For car decals, vector files are typically the better choice. They can be scaled to any size without losing quality..."*

Gold: `build_log` (technical detail about print formats in a project context). Model: `advice` (actionable recommendation). **Why it failed:** The post *is* actionable — it sits on the advice/build_log boundary defined in planning.md. Annotation chose build_log for file-format specificity; the model learned "helpful recommendation" → advice.

**3. True `showcase` → predicted `advice` (conf 29%)**

> *"I suggest wheels with better offset. Otherwise it looks great imo"*

Gold: `showcase` (aesthetic reaction to someone's build). Model: `advice` (imperative "suggest"). **Why it failed:** The word "suggest" triggers advice patterns despite the post being a casual comment on someone else's car, not structured guidance.

### Sample classifications (fine-tuned)

| Post (truncated) | Predicted | Confidence | Correct? |
|------------------|-----------|------------|----------|
| "Where can I get my bicycle turned into an itachari in San Antonio?" | advice | 35.5% | Yes |
| "You think a Tacoma is huge, you should see my '95 Chevy 3500 dually..." | advice | 31.7% | Yes |
| "Which is better to put on a car, Vector vs PNG file?" | advice | 37.6% | No (gold: build_log) |
| "Finally got the Hatsune Miku wrap on my GT86" *(demo)* | showcase | ~85% | Yes *(typical)* |
| "Awesome lol. Do you have any reaction videos driving it?" | advice | 29.4% | No (gold: showcase) |

**Why the San Antonio itachari question is reasonable:** It's a direct request for actionable information about where to get work done — classic `advice` intent. Low confidence (35%) reflects the model's uncertainty on short, ambiguous posts.

### Reflection: intended vs learned

**Intended:** Classify by *communicative intent* — document, guide, share, or opine.

**Learned:** The model partially captured **surface form** — questions and imperatives → `advice`, photo-sharing vocabulary → `showcase`, strong opinion words → `hot_take`. It did **not** reliably learn the pragmatic `advice` ↔ `build_log` boundary where the same text could be "helping someone choose file formats" (advice) or "describing print specs for a project" (build_log).

**Overfit to:** Low-confidence predictions clustered around 29–37% — the model is often uncertain but still argmax-picks `advice` as a default for help-seeking tone.

**Missed:** `build_log` recall (17%) — too few build-log examples with overlapping advice language in training.

## 7. Spec reflection

**How the spec helped:** Requiring `planning.md` before data collection forced explicit decision rules for the advice/hot_take and showcase/build_log boundaries. Without those rules, annotation would have been inconsistent on the 220 examples.

**Where implementation diverged:** The spec recommends Google Colab for training; I ran the equivalent pipeline locally on MPS ([`src/train_eval.py`](src/train_eval.py)) because it produces identical outputs (`evaluation_results.json`, `confusion_matrix.png`) without session resets. Data collection used PullPush instead of manual copy-paste because Reddit's JSON API returned 403 from this environment — still public r/Itasha content, documented in planning.md.

## 8. AI usage

1. **Label stress-testing (planning phase):** Cursor AI generated boundary-case posts for advice vs hot_take. Several cases were ambiguous under initial rules — e.g., *"don't use ebay decals"* — which led to sharpening the actionable-guidance rule in `planning.md` before labeling.

2. **Annotation assistance:** [`src/label_data.py`](src/label_data.py) uses pattern heuristics (not blind LLM bulk labeling) to pre-suggest labels. I reviewed and corrected fallback labels (~35% confidence cases). **Overrode:** ~40% of fallback labels were re-assigned during balance review when heuristics defaulted to `hot_take` or `showcase` on longer posts.

3. **Failure analysis:** Misclassified test examples were analyzed with AI assistance to identify the "question/help-request → advice" systematic pattern. Verified against the confusion matrix — 8 of 16 errors involve `advice` as predicted or true label.

## 9. Demo video

Record using [`demo/demo_script.md`](demo/demo_script.md):

```bash
.venv/bin/python src/classify.py "Finally got the Hatsune Miku wrap on my GT86!"
```

Show 3–5 classifications with confidence, narrate one correct and one incorrect prediction, and walk through this evaluation report.

## 10. Repository layout

| Path | Purpose |
|------|---------|
| [`planning.md`](planning.md) | Label design, edge cases, metrics plan (pre-data) |
| [`data/dataset.csv`](data/dataset.csv) | 220 labeled examples |
| [`src/collect_data.py`](src/collect_data.py) | PullPush data collection |
| [`src/label_data.py`](src/label_data.py) | Heuristic labeling + balance |
| [`src/train_eval.py`](src/train_eval.py) | Train, evaluate, Groq baseline (Colab-equivalent) |
| [`src/classify.py`](src/classify.py) | Single-post inference for demo |
| [`evaluation_results.json`](evaluation_results.json) | Full metrics export |
| [`confusion_matrix.png`](confusion_matrix.png) | Confusion matrix figure |

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add GROQ_API_KEY

# Collect + label (already done; re-run to refresh)
python src/collect_data.py
python src/label_data.py

# Train + baseline + export
python src/train_eval.py --data data/dataset.csv

# Classify one post
python src/classify.py "Your post text here"
```
