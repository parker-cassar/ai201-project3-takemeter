#!/usr/bin/env python3
"""Manual adjudication pass for dataset labels per planning.md taxonomy."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "dataset.csv"

# Corrections keyed by unique substring (must appear in text).
# Format: (needle, correct_label, reason)
ADJUDICATIONS: list[tuple[str, str, str]] = [
    # --- heuristic fallback: mislabeled praise/reactions as hot_take ---
    ("I don't own an Itasha, yet, but if i can give my 2 cents", "advice", "actionable character-selection guidance"),
    ("Thank you! You are in Florida", "showcase", "reaction to someone's build in thread"),
    ("I just took this today. Lmao", "showcase", "sharing a photo of a spotted build"),
    ("I saw the title and i thought it was referring to a real ramen", "showcase", "casual confused reaction"),
    ("For being a lewd anime, i give you all the props", "showcase", "admiration for someone's build"),
    ("I really appreciate the detailed response", "showcase", "gratitude reaction, not opinion"),
    ("Don't have an itasha but now it looks like I have something to do", "showcase", "event-interest reaction"),
    ("That's really nice ! Seems like it was an easy choice", "showcase", "praise for someone's build"),
    ("I like it. Haters gonna hate", "showcase", "positive reaction to a build"),
    ("The elderly will cower in fear", "showcase", "playful praise for a build"),
    ("Cool, always see things like this being anime", "showcase", "casual reaction"),
    ("We absolutely do and your truck is dope af", "showcase", "praise for OP's build"),
    ("Dang definitely want to do something like that on my car", "showcase", "admiration/aspiration reaction"),
    ("That's really cool ! Indeed, having a paint that already matches", "showcase", "praise plus casual observation"),
    # --- heuristic fallback: own-project stories mislabeled hot_take ---
    ("Indeed she loved the idea so she gave me the autograph", "build_log", "documents poster's own project timeline"),
    ("Thanks everyone who's complimented my new itasha car", "build_log", "own build with VA permission details"),
    ("No problem, for my first itasha took me literally months", "build_log", "documents own design process"),
    ("I settled on Mitsuri before i even bought the car", "build_log", "own project character choice story"),
    ("Went for lucoa, cuz adult and also bewbs", "build_log", "own character choices for projects"),
    ("Awesome we're working on a Nezuko car right now", "build_log", "WIP project update"),
    ("At 300 a head for character designs, i unfortunately had to keep it to the main 4", "build_log", "own project cost detail"),
    ("Jealous!  Our van is about to be wrapped.", "build_log", "upcoming own wrap project"),
    ("It's full hood and 2/3 of the car covered. You won't tell when it's dark", "build_log", "describes own wrap coverage"),
    ("I have no idea i had mine made by Xpress Skins", "build_log", "mentions own wrap shop"),
    ("New livery, who this?", "build_log", "documents own livery result"),
    ("Mines a slightly modified version of the same miku", "build_log", "describes own build variant"),
    ("Bolbo time", "build_log", "WIP on own car mods"),
    ("I just got my first bike and I'm curious where did you get that skin", "advice", "asking where to get a wrap"),
    ("of the art being printed for the wrap", "advice", "technical print-resolution question"),
    ("Someone suggested the entire spoiler being pink", "advice", "design-option discussion in advice thread"),
    ("getting into a vtuber could prob help with some with the longevity aspect", "advice", "actionable character-longevity tip"),
    ("Yeah I guess it would depend. But in my case, I do not follow any vtuber", "advice", "character-selection guidance in thread"),
    ("Fair enough ! At first, I thought the same, a character that fit the design", "advice", "explains motivation in advice thread"),
    ("This seems like something that would be incredibly easy to do yourself", "advice", "actionable DIY guidance for bike wraps"),
    ("Well, it's true Miku is forever, but good anime characters seldom lose their luster", "advice", "character-selection guidance with examples"),
    ("I rewatched and replayed the games and anime and saw which one had more of an impact", "advice", "character-selection guidance: go with your heart"),
    ("Yeah makes sense ! I also thought like that. Both the characters I mentioned", "advice", "character-selection discussion"),
    ("Yeah that sounds goods. I am certainly not trying to put a popular character", "advice", "character-longevity reasoning"),
    ("No problem! Im sure there are other companies out there that do similar work", "advice", "actionable shop-search guidance"),
    ("And where would I put them?!", "build_log", "explains own multi-character layout decisions"),
    # --- heuristic fallback: misc ---
    ("Summer Shop", "showcase", "sharing artwork image"),
    ("Don\u2019t have an itasha but now it looks like I have something to do", "showcase", "event-interest reaction"),
    ("Thanks everyone who\u2019s complimented my new itasha car", "build_log", "own build with VA permission details"),
    ("Awesome we\u2019re working on a Nezuko car right now", "build_log", "WIP project update"),
    ("It\u2019s full hood and 2/3 of the car covered", "build_log", "describes own wrap coverage"),
    ("Mitsuri Itasha person again: decided not to go with pink and green spoiler", "build_log", "own ongoing design decisions"),
    ("I got 5 or 6 people saying the spoiler being colored is too much", "build_log", "own project design iteration"),
    ("So you could afford over 6k for it with 4 characters but couldn't spend another 300", "hot_take", "critical opinion without actionable guidance"),
    ("Thank you! Your message is exactly what I was searching for", "advice", "gratitude in character-selection advice thread"),
    ("Sorry this won't be helpful info. I just wanted to say I've never heard of this term", "showcase", "discovery reaction, not opinion"),
    ("Itasha Trination Meetup: 2nd Year", "showcase", "event announcement, not guidance"),
    ("The entry list is here:", "showcase", "sharing event link"),
    # --- scored rows: cost questions labeled build_log ---
    ("How much was the print and install cost", "advice", "asking for cost info, not documenting own project"),
    ("How much did it cost to print and install your wrap? Looks great", "advice", "asking OP for cost info"),
    ("Bay area vinyl printing shop", "advice", "asking where to print custom wrap"),
    ("Vinyl pricing", "advice", "asking what a livery would cost"),
    # --- scored rows: own-project updates labeled showcase ---
    ("I updated my itasha (Camilla from Fire Emblem)", "build_log", "own project update"),
    ("4.3k design and print. 1.8k install", "build_log", "own project cost specs"),
    ("My Hakos Baelz Itasha!", "build_log", "documents own completed wrap with shop details"),
    ("Here's my MIKUxKIROMI Miata", "build_log", "own build with designer and self-install credit"),
    # --- scored rows: advice mislabeled build_log ---
    ("Should I take the L", "advice", "asking whether to abandon commissioned art project"),
    ("Few things to consider when getting a itasha, this is how I would plan it out", "advice", "step-by-step planning guidance"),
    ("Depending on the car, just start with a hood wrap or a back window design", "advice", "actionable beginner guidance"),
    ("Thanks! Motorsports tv does English commentary coverage", "advice", "answers how to watch races"),
    ('Did you get any "Trouble" riding your itasha', "advice", "asking community about vandalism concerns"),
    ("1. Make a list of 3-5 of your favorite characters then from there figure out", "advice", "numbered how-to guidance for newcomers"),
    ("Is it safe to commission itasha wraps from Fiverr?", "advice", "safety/pricing question for newcomers"),
    ("How to print out larger, vinyl stickers?", "advice", "asking where to print large stickers"),
    ("Any Itasha in Sweden? (Europe)", "advice", "asking if local owners exist"),
    ("To be honest stay away from the mainstream", "advice", "vendor/pricing recommendation"),
    ("Thats a very cool idea, you have lots of options. You will want to start by getting the design", "advice", "vendor recommendations and pricing guidance"),
    ("Aliexpress Itasha - question to those who bought from there", "advice", "asking about AliExpress quality and sellers"),
    ("Problem with image usage rights", "advice", "seeking help with rights dilemma"),
    ("Need a few tips for my future itasha", "advice", "material-selection question"),
    ("Pre-made wraps aren't very common - this is very much a custom area", "advice", "explains custom wrap workflow to newcomer"),
    ("As a general rule of thumb, more often than not, designs found online/pre-made are often stolen", "advice", "actionable warning about stolen art"),
    ("Itasha Beginner looking to upgrade husbands car", "advice", "asking for tips on wrapping husband's car"),
    ("GR86 itasha ideas (help)", "advice", "asking fellow owners for wrap-area advice"),
    ("those teeth lights are dope!! where'd u get them?", "advice", "asking where to buy parts"),
    # --- scored rows: opinion mislabeled showcase ---
    ("man what would possess you to completely plaster your truck", "hot_take", "critical opinion about sexualized wraps"),
    ("Come on man, why do you have to make everyone around you look at pornography?", "hot_take", "critical opinion about lewd wrap"),
    # --- scored rows: story mislabeled advice ---
    ("Lol you should've seen when I saw a Rikka and Yuuta couple cosplay", "showcase", "convention spotting story, not guidance"),
    ("If you collect figures, she's getting a new, fantastic looking [Figma]", "showcase", "tangential product mention, not wrap guidance"),
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def apply_adjudications(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    changes = 0
    for needle, new_label, reason in ADJUDICATIONS:
        mask = df["text"].str.contains(re.escape(needle), na=False, regex=True)
        for idx in df.index[mask]:
            old_label = df.at[idx, "label"]
            if old_label != new_label:
                df.at[idx, "label"] = new_label
                df.at[idx, "notes"] = f"adjudicated: {old_label} -> {new_label} ({reason})"
                changes += 1
    return df, changes


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    before = df["label"].value_counts().to_dict()
    df, n_changes = apply_adjudications(df)
    after = df["label"].value_counts().to_dict()

    df.to_csv(DATA_PATH, index=False)
    print(f"Adjudicated {n_changes} labels -> {DATA_PATH}")
    print("Before:", before)
    print("After: ", after)


if __name__ == "__main__":
    main()
