# TakeMeter Demo Script (~3–5 minutes)

Record a screen capture of the terminal running `src/classify.py` plus a walkthrough of this README's Evaluation Report section.

## Setup (before recording)

```bash
cd ai201-project3-takemeter
source .venv/bin/activate   # or: .venv/bin/python ...
```

## Part 1: Classify 3–5 posts (show label + confidence)

Run each command and leave output visible:

```bash
# 1 — Correct showcase (short praise)
.venv/bin/python src/classify.py "Finally got the Hatsune Miku wrap on my GT86 — photos in comments!"

# 2 — Correct advice (actionable question)
.venv/bin/python src/classify.py "Where can I get my bicycle turned into an itachari in San Antonio?"

# 3 — Correct hot_take (opinion without detail)
.venv/bin/python src/classify.py "Most itasha on this sub are just AliExpress stickers slapped on a Corolla."

# 4 — Incorrect prediction (model confuses advice vs build_log)
.venv/bin/python src/classify.py "Which is better to put on a car, Vector vs PNG file? Any help would be appreciated!"

# 5 — Low-confidence failure (showcase → advice)
.venv/bin/python src/classify.py "Awesome lol. Do you have any reaction videos driving it?"
```

### Narration: one CORRECT prediction

> "This Miku wrap post is labeled **showcase** at high confidence. That fits — it's sharing a finished result with no install specs or how-to guidance. The model picked up on the 'finally got my wrap' sharing pattern."

### Narration: one INCORRECT prediction

> "This vector-vs-PNG question is labeled **build_log** in our gold data because it's about file formats for printing, but the model predicted **advice**. It's a reasonable mistake — the post reads like a help request, and the model over-weighted the question format over the technical file-format topic."

## Part 2: Evaluation report walkthrough (~1 min)

Scroll through README sections:
- Overall accuracy + macro-F1 comparison table (fine-tuned vs Groq baseline)
- Confusion matrix — point out **advice** row (many true advice → predicted build_log or vice versa)
- One failure analysis bullet (advice ↔ build_log boundary)
- Reflection: model learned "question/help-request tone" more than pragmatic intent

## Part 3: Close

> "TakeMeter beats the zero-shot baseline on macro-F1 but both sit around 48% accuracy — the advice/build_log boundary is the main failure mode on this 220-example r/Itasha dataset."
