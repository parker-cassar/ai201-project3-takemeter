# TakeMeter Planning Document — r/Itasha

Written before data collection. Updated after annotation with difficult-case notes.

---

## 1. Community

**Community:** [r/Itasha](https://www.reddit.com/r/Itasha/) — a Reddit community dedicated to anime-themed vehicle wraps and decals ("itasha").

**Why this community:** Itasha enthusiasts share finished builds, work-in-progress logs, install advice, and strong opinions about what counts as a "real" itasha vs. cheap ebay decals. The discourse is text-heavy (build stories in comments, advice threads, aesthetic debates) and varies meaningfully in substance — from "here's my car" photo posts to detailed wrap-shop walkthroughs to culture-war hot takes. That variation maps cleanly onto a classification task grounded in how regulars actually talk about quality.

**Why it's a good fit:** Posts are public, plentiful enough for 200+ examples, and the community implicitly sorts content (a detailed build log gets different engagement than a drive-by "ebay decals ruin the scene"). The labels reflect distinctions members already make, not an external quality judgment.

---

## 2. Labels

Four labels, mutually exclusive, assigned by **dominant communicative intent**:

| Label | Definition |
|-------|------------|
| **build_log** | Documents a specific itasha project with concrete details (materials, shop, cost, timeline, design process, or install steps). |
| **advice** | Gives actionable guidance to someone planning, buying, or installing a wrap or decal. |
| **showcase** | Primarily shares a finished or spotted itasha, expresses admiration, or reacts to a build with little or no technical argument. |
| **hot_take** | States a bold opinion about itasha culture, aesthetics, or trends without supporting detail or actionable guidance. |

### Examples per label

**build_log**
1. *"Wrapped at XYZ Vinyl in Portland — $2,800 for full hood + doors. Art is custom vector of Rem, took the shop 3 days. Used 3M 1080 series."*
2. *"Progress update: rear quarter panels done, windshield decal tomorrow. Cricut cut the small badges at home, pro shop handled the large panels."*

**advice**
1. *"If you're doing a rear-window wrap, check local tint laws first — some states won't let you cover the entire back glass."*
2. *"Don't cheap out on laminate if you daily the car; UV will fade unlaminated prints in one summer."*

**showcase**
1. *"Finally got the Hatsune Miku wrap on my GT86 — photos in comments!"*
2. *"Spotted this Itasha at Anime Expo, insanely clean character placement on the hood."*

**hot_take**
1. *"Most 'itasha' on this sub are just AliExpress stickers slapped on a Corolla — that's not the culture."*
2. *"Full-body waifu wraps on daily drivers are cringe; partial hood/window is the only tasteful way."*

### Uncertain example per label (stress-test)

| Label | Uncertain case |
|-------|----------------|
| build_log | Post shows photos + one line "shop did great work" — could be showcase if no project details. |
| advice | *"Don't use ebay decals"* with no follow-up — hot_take if no actionable how-to. |
| showcase | *"Love the color match on this"* — showcase unless it includes specific technical praise (then build_log-adjacent). |
| hot_take | Post with one stat (*"wraps cost $3k+"*) but no reasoning — still hot_take if assertive, not advice. |

---

## 3. Hard Edge Cases

### Primary ambiguous boundary: `advice` ↔ `hot_take`

**Example:** *"If you're going to itasha, please don't use ebay decals or vinyls. Itashas should be unique to your car and be another form of love for your favorite character."*

Could be **advice** (tells you what not to do) or **hot_take** (cultural opinion about "real" itasha).

**Decision rule:** If the post includes **actionable guidance** (specific steps, legal/practical constraints, material choices, or a clear do/don't a newcomer could act on), label **advice**. If it is primarily **normative opinion** about the scene without concrete steps, label **hot_take**.

→ The example above: **advice** (explicit don't + implied action: use custom/unique art).

### Secondary boundary: `showcase` ↔ `build_log`

**Example:** *"Finally I have summer rims on (2nd pic winter rims for comparison)"* with photos.

**Decision rule:** If the post documents **project-specific process or specs** (cost, shop, materials, timeline, install method), label **build_log**. If it is primarily **sharing the result** with minimal or no technical detail, label **showcase**.

→ The example above: **showcase** (comparison photos, no install/process details).

### Secondary boundary: `showcase` ↔ `hot_take`

**Example:** *"insanely cool design for an insanely cool character. good shit!"*

**Decision rule:** Short praise or reaction to someone else's build → **showcase**. Normative claim about the community or aesthetics → **hot_take**.

---

## 4. Data Collection Plan

**Source:** Public posts and comments from r/Itasha via the PullPush archive API (Reddit JSON blocked from this environment; PullPush serves historical public Reddit data).

**Target:** ≥200 labeled examples after filtering (remove deleted, bot, link-only, &lt;5 words).

**Per-label targets (aim ~25% each):**

| Label | Target count |
|-------|-------------|
| build_log | 50–60 |
| advice | 50–60 |
| showcase | 50–60 |
| hot_take | 50–60 |

**If underrepresented after 200:** Collect additional pages from PullPush, prioritizing comment threads on advice/build posts for `advice` and `build_log`, and debate threads for `hot_take`.

**Collection script:** `src/collect_data.py` → raw JSON in `data/raw/` → `src/label_data.py` → `data/dataset.csv`.

**Labeling process:** Each example read against definitions above. Rule-based pre-label suggestions reviewed and corrected manually in the labeling script's adjudication pass. Difficult cases noted in the `notes` column.

---

## 5. Evaluation Metrics

| Metric | Why |
|--------|-----|
| **Overall accuracy** | Required baseline; easy to interpret on held-out test set. |
| **Macro-F1** | Primary metric — treats all four labels equally despite mild imbalance; a model that ignores `hot_take` should score poorly. |
| **Per-class precision / recall / F1** | Shows which boundaries fail (e.g., advice vs hot_take confusion). |
| **Confusion matrix** | Directional errors (true advice → predicted hot_take) are actionable for label revision. |

Accuracy alone is insufficient: a majority-class predictor could look "okay" on accuracy while failing on rare labels. Macro-F1 + per-class F1 catch that.

---

## 6. Definition of Success

**Useful deployment threshold:** Macro-F1 ≥ **0.65** on held-out test set **and** fine-tuned model beats Groq zero-shot baseline on macro-F1 by ≥ **0.05**, with no single class F1 below **0.50**.

**"Good enough" for a community moderation/ tagging tool:** Per-class F1 ≥ **0.60** for at least 3 of 4 labels, and systematic errors limited to one label pair (diagnosable).

**Acceptable if missed:** Macro-F1 0.55–0.65 with clear failure analysis — honest negative results are valid if the write-up explains why (small data, subjective boundaries, class confusion).

---

## 7. AI Tool Plan

### Label stress-testing
Before annotating 200 examples, prompt an LLM with these label definitions and ask for 10 posts sitting on the advice/hot_take and showcase/build_log boundaries. Review whether each post has an unambiguous label under our decision rules. Revise rules if not.

### Annotation assistance
Use rule-based pre-labeling in `src/label_data.py` (pattern heuristics from definitions), then manual adjudication of uncertain cases (confidence score &lt; threshold or heuristic disagreement). Track pre-labeled rows via `notes` column (`"heuristic: advice, adjudicated: hot_take"`).

**Decision:** Use heuristic pre-label + human-style adjudication pass; do not bulk-accept LLM labels without review.

### Failure analysis
After test-set evaluation, paste misclassified examples into an LLM and ask for systematic patterns (sarcasm, short posts, advice/hot_take overlap). Verify each pattern against the confusion matrix and re-read 5+ examples before including in README.

---

## 8. Difficult Annotation Decisions (filled after labeling)

1. **`advice` vs `hot_take`** — *"It's common in germany to do that"* (context: winter/summer tire discussion). Could be casual observation or advice. **Decision:** **showcase** — observational, not directed guidance to the reader.

2. **`build_log` vs `showcase`** — *"Wrapped my daily — shop did an amazing job, very happy with how the colors pop."* Has project mention but no specs. **Decision:** **showcase** — result-sharing dominates; no materials/cost/timeline.

3. **`showcase` vs `hot_take`** — *"Most people here don't understand what real itasha is."* Borderline reaction vs opinion. **Decision:** **hot_take** — normative claim about the community, no actionable detail.
