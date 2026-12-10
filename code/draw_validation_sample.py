"""Draw a 50-post validation sample from the gated, analyzed games.

The original 150 hand labels (`data/raw-data/stance_labels.csv`) came entirely
from the 26 games collected with the hybrid query, which was abandoned on
12/9. The 76% accuracy figure is therefore measured on a retrieval
distribution the production data does not have. This script draws a fresh
sample from the games actually being analyzed, so the reported accuracy is
about the analyzed data.

Two design points that matter:

1. The emitted CSV is **blind** -- it carries no predicted label. Predictions
   go to a separate key file. Seeing the classifier's answer while labeling
   would anchor the labels and inflate agreement.
2. All 50 rows are test. This set is for measurement, not prompt tuning. The
   prompt is frozen; re-tuning against these labels would re-create the
   dev-set contamination this sample exists to avoid.

Gated games are identified as those present in `collection_meta.jsonl`, which
was added at the same time as the unconditional gating decision. Verified: the
26 games without a meta row are exactly the 26 hybrid-query games.
"""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

RAW = Path("data/raw-data")
PROC = Path("data/processed-data")

SEED = 5000
N_SAMPLE = 50
MIN_STANCE_POSTS = 3  # the analyzed-sample threshold; weight by count above it

OUT_LABEL = RAW / "stance_labels_gated.csv"
OUT_KEY = PROC / "stance_labels_gated_key.csv"


def abbrev_to_nickname(games):
    """Map 'phi' -> '76ers' without trusting the order of `outcomes`.

    The games file stores abbreviations in `away`/`home` and nicknames in
    `outcomes`, but the plan flagged that outcome order is not guaranteed to
    match the away-home slug order. So derive the map by intersection instead:
    across every game a team plays, its own nickname is the only one that
    appears in all of them. Opponents vary, so they drop out.

    Verified on the full file: all 30 abbreviations resolve to exactly one
    nickname. (The same check also showed `outcomes` is ordered (away, home)
    in all 1,456 games, which settles the price-to-home-team mapping — but
    this function does not depend on that.)
    """
    cand = {}
    for g in games:
        o = set(g.get("outcomes") or [])
        if len(o) != 2:
            continue
        for ab in (g["away"], g["home"]):
            cand[ab] = o if ab not in cand else (cand[ab] & o)

    unresolved = {a: s for a, s in cand.items() if len(s) != 1}
    if unresolved:
        raise ValueError(f"ambiguous team abbreviations: {unresolved}")
    return {a: next(iter(s)) for a, s in cand.items()}


def load_team_names():
    """slug -> (away nickname, home nickname).

    Nicknames, not abbreviations: the original 150-label set used them so that
    labeling did not require decoding 'tor at phi' 150 times, and rule 1 of the
    labeling scheme ("the label is relative to THAT post's home and away team")
    is only workable if the matchup is readable at a glance.
    """
    games = json.load(open(RAW / "nba_games_all.json"))
    nick = abbrev_to_nickname(games)
    return {
        g["slug"]: (nick[g["away"]], nick[g["home"]])
        for g in games
        if g.get("slug") and g["away"] in nick and g["home"] in nick
    }


def main():
    rng = random.Random(SEED)

    gated = {json.loads(l)["slug"] for l in open(RAW / "collection_meta.jsonl")}
    teams = load_team_names()

    preds = list(csv.DictReader(open(PROC / "stance_labels_pred.csv")))
    by_game = defaultdict(list)
    for r in preds:
        by_game[r["game_slug"]].append(r)

    # The analyzed sample: gated query, and enough stance posts to survive
    # cleaning. Accuracy measured here is accuracy on the data that feeds
    # stance_skew.
    analyzed = {}
    for slug, rows in by_game.items():
        if slug not in gated:
            continue
        n_stance = sum(1 for r in rows if r["label"] in ("home", "away"))
        if n_stance >= MIN_STANCE_POSTS:
            analyzed[slug] = rows

    # Posts already hand-labeled, keyed on (game, post): the same post can
    # appear in two matchups with different gold labels, so post_id alone is
    # not the unit.
    already = {
        (r["game_slug"], r["post_id"])
        for r in csv.DictReader(open(RAW / "stance_labels.csv"))
    }

    # One post per author per game, matching the cleaning rule. Deterministic
    # pick so the draw is reproducible.
    pool = []
    for slug, rows in sorted(analyzed.items()):
        seen_authors = set()
        for r in sorted(rows, key=lambda r: r["post_id"]):
            if (slug, r["post_id"]) in already:
                continue
            if r["author_id"] in seen_authors:
                continue
            seen_authors.add(r["author_id"])
            pool.append(r)

    sample = rng.sample(pool, N_SAMPLE)
    rng.shuffle(sample)  # so predicted labels are not clustered in file order

    with open(OUT_LABEL, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["post_id", "game_slug", "away_team", "home_team",
             "matchup", "split", "text", "LABEL"]
        )
        for r in sample:
            away, home = teams.get(r["game_slug"], ("?", "?"))
            w.writerow([
                r["post_id"], r["game_slug"], away, home,
                f"{away} at {home} (HOME={home})",
                "test", r["text"], "",
            ])

    with open(OUT_KEY, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["post_id", "game_slug", "pred", "pred_confidence"])
        for r in sample:
            w.writerow([r["post_id"], r["game_slug"],
                        r["label"], r["confidence"]])

    print(f"gated games: {len(gated)} | analyzed (>= {MIN_STANCE_POSTS} stance): {len(analyzed)}")
    print(f"dedup pool: {len(pool)} posts -> sampled {len(sample)}")
    print(f"\nwrote {OUT_LABEL}  (blind, label this one)")
    print(f"wrote {OUT_KEY}  (predictions, do not open until labeling is done)")

    dist = defaultdict(int)
    for r in sample:
        dist[r["label"]] += 1
    print("\npredicted distribution of the draw (for your information only):")
    for k in ("home", "away", "info", "none"):
        print(f"  {k:5s} {dist[k]:2d}")


if __name__ == "__main__":
    main()
