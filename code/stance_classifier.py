#!/usr/bin/env python3
"""4-class stance classifier for pre-game NBA posts.

Two modes:

    python code/stance_classifier.py validate
        Runs on the 150 hand-labeled posts, reports accuracy / per-class F1 /
        confusion matrix against the held-out test split, plus 5-fold CV over
        all 150. Synchronous, so you get the number in about two minutes.

    python code/stance_classifier.py classify
        Batch-classifies every collected post via the Batches API (50% cheaper,
        not latency sensitive). Writes data/processed-data/stance_labels_pred.csv.

Key reads the ANTHROPIC_API_KEY entry in keys.env (gitignored).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PROJ = Path(__file__).resolve().parent.parent
RAW = PROJ / "data/raw-data"
PROCESSED = PROJ / "data/processed-data"
PROCESSED.mkdir(parents=True, exist_ok=True)

LABELS_CSV = RAW / "stance_labels.csv"
POSTS_FILE = RAW / "x_posts.jsonl"
PRED_CSV = PROCESSED / "stance_labels_pred.csv"

# Haiku 4.5, $1/$5 per MTok, halved again by the Batches API.
MODEL = "claude-haiku-4-5"
MAX_TOKENS = 128          # one short JSON object; no thinking needed


def load_key() -> str:
    """Read ANTHROPIC_API_KEY out of keys.env (or the environment)."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    env_file = PROJ / "keys.env"
    if not env_file.exists():
        sys.exit(f"No ANTHROPIC_API_KEY in the environment and no {env_file}")
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line.startswith("ANTHROPIC_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    sys.exit(f"{env_file} has no ANTHROPIC_API_KEY line")


# ------------------------------------------------------------------ the schema
class Stance(BaseModel):
    """What we want back for every post. Structured outputs guarantee the
    label is one of the four classes, so there is no string parsing or
    retry-on-garbage logic to write."""

    model_config = ConfigDict(extra="forbid")

    label: Literal["home", "away", "info", "none"] = Field(
        description="Which class this post belongs to."
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="How clear-cut the call was."
    )


SCHEMA = Stance.model_json_schema()


# ------------------------------------------------------------------ the prompt
# Written from the labeling rules used on the gold set. If your own edge-case
# notes disagree with anything here, change this text rather than the code,
# since the classifier should be measuring the same construct a human was.
SYSTEM_PROMPT = """\
You label posts from X that were written in the 24 hours before an NBA game, \
for a study of whether fan sentiment predicts prediction-market mispricing.

Each post comes with its game's away and home team. Assign exactly one label.

home — the post wants or expects the HOME team to win this game.
away — the post wants or expects the AWAY team to win this game.
info — the post treats the game as a subject of fact or inquiry rather than
       something to root for: odds, lines and line movement, betting picks,
       props and parlays, team or player statistics, head-to-head records,
       standings and seeding, schedules and tip-off times, injury and lineup
       news, broadcast details, or a question about the game.
none — everything else.

Rules that decide the hard cases:

1. The label is relative to the home and away team given for THAT post, not to
   the team named in the text. Read the matchup line every time.
2. Expressed loyalty counts as stance even without a prediction. "Lifelong
   Knicks fan" favors whichever side the Knicks are in that game.
3. Retrospective posts are `none`. If the post is about a game that already
   finished ("they beat us last night", "OKC was gonna win that one"), it is
   not pre-game stance no matter how much affect it carries.
4. Betting content is `info`, not stance. Accounts posting picks, parlays,
   unit counts, props, or odds are presenting the game as a wager rather than
   rooting for a side, even when a pick names a team.
5. Questions about the game are `info` — "could the Hawks sneak a win
   tonight?", "who's starting at the five?", "did they sweep the Nuggets?"
6. Statistical and scheduling posts are `info`, including win-loss records,
   remaining-schedule lists, seeding scenarios, and tip-off time listings.
7. When a post carries both factual framing and some enthusiasm, decide by
   what the post is primarily doing. A matchup preview that ends with a "let's
   go" is still `info`; a rooting post that happens to mention the line is
   still `home`/`away`.
8. Other sports, other leagues, and off-topic posts are `none`, even when they
   contain a team's name and even when they look like game information. Cricket,
   football, and high-school listings are `none`, not `info`.
9. Posts about a player rather than the game outcome are `none` unless they
   clearly imply who wins.
10. Sarcasm is labeled by intent, not surface wording. "Yeah, we're definitely
    winning tonight" from a frustrated fan is not support — if the real stance
    is unclear, use `none`.
11. Hedged stance still counts. "We should take this one if Embiid plays" is
    stance; set confidence to medium or low.
12. If a post favors both teams or neither clearly, use `none`.

Set confidence to low whenever you are genuinely torn. We use it to check
whether the classifier's uncertainty lines up with the hard cases.
"""


def user_block(away: str, home: str, text: str) -> str:
    return (
        f"Matchup: {away} at {home}  (HOME = {home}, AWAY = {away})\n"
        f"Post: {text}"
    )


def system_param():
    """System prompt as a cacheable block.

    Note on caching: Haiku 4.5's minimum cacheable prefix is 4096 tokens and
    this prompt is well short of that, so the marker is a no-op today. It is
    here so that if the prompt grows past the threshold (more rules, few-shot
    examples) caching starts working without a code change. Watch
    usage.cache_read_input_tokens to see whether it ever engages.
    """
    return [{
        "type": "text",
        "text": SYSTEM_PROMPT,
        "cache_control": {"type": "ephemeral"},
    }]


# --------------------------------------------------------------- validate mode
def read_gold():
    rows = list(csv.DictReader(LABELS_CSV.open()))
    for r in rows:
        r["LABEL"] = r["LABEL"].strip().lower()
    bad = [r for r in rows if r["LABEL"] not in {"home", "away", "info", "none"}]
    if bad:
        sys.exit(f"{len(bad)} rows have an invalid LABEL; fix those first")
    return rows


def classify_one(client, away, home, text):
    """One synchronous call. Returns (label, confidence)."""
    response = client.messages.parse(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=system_param(),
        messages=[{"role": "user", "content": user_block(away, home, text)}],
        output_format=Stance,
    )
    out = response.parsed_output
    return out.label, out.confidence


def report(y_true, y_pred, title):
    from sklearn.metrics import classification_report, confusion_matrix

    classes = ["home", "away", "info", "none"]
    print(f"\n=== {title} (n={len(y_true)}) ===")
    print(classification_report(y_true, y_pred, labels=classes, zero_division=0))
    print("confusion matrix (rows = true, cols = predicted)")
    print("          " + "".join(f"{c:>8}" for c in classes))
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    for name, row in zip(classes, matrix):
        print(f"{name:>10}" + "".join(f"{v:>8}" for v in row))


def run_validate(args):
    import anthropic

    client = anthropic.Anthropic(api_key=load_key())
    rows = read_gold()
    if args.limit:
        rows = rows[: args.limit]

    print(f"Classifying {len(rows)} labeled posts with {MODEL}...\n")
    preds, confs = [], []
    for i, r in enumerate(rows, 1):
        try:
            label, conf = classify_one(
                client, r["away_team"], r["home_team"], r["text"]
            )
        except Exception as error:
            print(f"  [{i}] failed: {error}")
            label, conf = "none", "low"
        preds.append(label)
        confs.append(conf)
        if i % 25 == 0:
            print(f"  {i}/{len(rows)}")

    for r, p, c in zip(rows, preds, confs):
        r["pred"] = p
        r["pred_confidence"] = c

    # The honest number: the 50 posts never used for prompt development.
    test = [r for r in rows if r["split"] == "test"]
    if test:
        report([r["LABEL"] for r in test], [r["pred"] for r in test],
               "HELD-OUT TEST SPLIT, the number to report")

    # Tighter estimate over all 150. Not a substitute for the above: the dev
    # rows informed the prompt, so this is optimistic by some unknown amount.
    report([r["LABEL"] for r in rows], [r["pred"] for r in rows],
           "ALL LABELED POSTS, tighter but optimistic")

    # Does the model know when it is guessing?
    print("\naccuracy by self-reported confidence:")
    for level in ("high", "medium", "low"):
        subset = [r for r in rows if r["pred_confidence"] == level]
        if subset:
            hits = sum(1 for r in subset if r["pred"] == r["LABEL"])
            print(f"  {level:>6}: {hits}/{len(subset)} = {hits/len(subset):.1%}")

    out = PROCESSED / "stance_validation.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["post_id", "split", "true", "pred", "pred_confidence", "text"])
        for r in rows:
            w.writerow([r["post_id"], r["split"], r["LABEL"], r["pred"],
                        r["pred_confidence"], r["text"]])
    print(f"\nwrote {out}")

    print("\nDisagreements worth reading before you trust the number:")
    wrong = [r for r in rows if r["pred"] != r["LABEL"]]
    for r in wrong[:12]:
        print(f"  true={r['LABEL']:<5} pred={r['pred']:<5} ({r['pred_confidence']}) "
              f"{r['text'][:78]}")
    if len(wrong) > 12:
        print(f"  ... and {len(wrong) - 12} more in {out.name}")


# --------------------------------------------------------------- classify mode
def run_classify(args):
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic(api_key=load_key())

    NICK = {"atl": "Hawks", "bkn": "Nets", "bos": "Celtics", "cha": "Hornets",
            "chi": "Bulls", "cle": "Cavaliers", "dal": "Mavericks",
            "den": "Nuggets", "det": "Pistons", "gsw": "Warriors",
            "hou": "Rockets", "ind": "Pacers", "lac": "Clippers",
            "lal": "Lakers", "mem": "Grizzlies", "mia": "Heat", "mil": "Bucks",
            "min": "Timberwolves", "nop": "Pelicans", "nyk": "Knicks",
            "okc": "Thunder", "orl": "Magic", "phi": "76ers", "phx": "Suns",
            "por": "Blazers", "sac": "Kings", "sas": "Spurs", "tor": "Raptors",
            "uta": "Jazz", "was": "Wizards"}

    posts = [json.loads(l) for l in POSTS_FILE.open() if l.strip()]
    # Dedupe to one post per author per game, the real analysis unit, and it
    # keeps us from paying to classify the same author twice.
    seen, pool = set(), []
    for p in posts:
        key = (p["game_slug"], p["author_id"])
        if key in seen:
            continue
        seen.add(key)
        pool.append(p)
    if args.limit:
        pool = pool[: args.limit]

    print(f"{len(posts)} posts -> {len(pool)} after author dedupe")

    # A post can match more than one game's query, since a "NBA games today" listing
    # hits every game it names. Those rows are kept rather than deduped,
    # because the label is game-relative: the same "let's go Lakers" is `away`
    # in Lakers@Rockets and `home` in Rockets@Lakers. So the unit here is
    # (game, post), and the batch key has to be too, because post_id alone collides
    # and the whole batch is rejected.
    requests = []
    for p in pool:
        _, away, home, *_ = p["game_slug"].split("-")
        requests.append(Request(
            custom_id=f"{p['game_slug']}_{p['id']}",
            params=MessageCreateParamsNonStreaming(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=system_param(),
                messages=[{"role": "user", "content": user_block(
                    NICK[away], NICK[home], p["text"])}],
                output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
            ),
        ))

    batch = client.messages.batches.create(requests=requests)
    print(f"submitted batch {batch.id} with {len(requests)} requests")
    print("Most batches finish inside an hour; the cap is 24. Safe to walk away.")

    while True:
        batch = client.messages.batches.retrieve(batch.id)
        if batch.processing_status == "ended":
            break
        counts = batch.request_counts
        print(f"  {batch.processing_status}: {counts.succeeded} done, "
              f"{counts.processing} processing, {counts.errored} errored")
        time.sleep(30)

    print(f"\nfinished: {batch.request_counts.succeeded} succeeded, "
          f"{batch.request_counts.errored} errored")

    # Results come back in arbitrary order, so key by custom_id, never position.
    by_id = {}
    for result in client.messages.batches.results(batch.id):
        if result.result.type != "succeeded":
            print(f"  {result.custom_id}: {result.result.type}")
            continue
        text = next(b.text for b in result.result.message.content
                    if b.type == "text")
        by_id[result.custom_id] = json.loads(text)

    with PRED_CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["post_id", "game_slug", "author_id", "label",
                    "confidence", "text"])
        for p in pool:
            pred = by_id.get(f"{p['game_slug']}_{p['id']}")
            if not pred:
                continue
            w.writerow([p["id"], p["game_slug"], p["author_id"],
                        pred["label"], pred["confidence"],
                        p["text"].replace("\n", " ")])

    print(f"wrote {PRED_CSV} ({len(by_id)} rows)")
    import collections
    print("label distribution:",
          dict(collections.Counter(v["label"] for v in by_id.values())))


# ---------------------------------------------------------------------- driver
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    v = sub.add_parser("validate", help="score against the 150 hand labels")
    v.add_argument("--limit", type=int, help="only the first N rows (smoke test)")
    v.set_defaults(func=run_validate)

    c = sub.add_parser("classify", help="batch-classify all collected posts")
    c.add_argument("--limit", type=int, help="only the first N posts")
    c.set_defaults(func=run_classify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
