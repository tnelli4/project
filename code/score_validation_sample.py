"""Score the gated validation sample once `LABEL` is filled in.

Reports the three numbers the project actually depends on:

1. Overall accuracy and macro F1 -- comparable to the 76% / 0.76 measured on
   the hybrid-query games, but now on the analyzed distribution.
2. Directional accuracy on stance posts. `stance_skew` is built from
   home-vs-away, so a post sent to the wrong *side* is the only error that
   biases gamma. The hybrid-query set gave 61/62.
3. Stance precision and its symmetry. The classifier predicts 58% stance
   against 41% in the gold set, so it over-assigns sides. Symmetric
   over-assignment dilutes a ratio without tilting it; asymmetric
   over-assignment biases gamma directly. This is the number that decides
   which of those is happening.
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

RAW = Path("data/raw-data")
PROC = Path("data/processed-data")

CLASSES = ["home", "away", "info", "none"]
STANCE = {"home", "away"}

# Accept common spellings so labeling does not have to be pedantic.
ALIASES = {
    "h": "home", "a": "away", "i": "info", "n": "none",
    "favors_home": "home", "favors_away": "away",
    "informational": "info", "": None,
}


def norm(x):
    x = (x or "").strip().lower()
    return ALIASES.get(x, x)


def main():
    gold_rows = list(csv.DictReader(open(RAW / "stance_labels_gated.csv")))
    key = {
        (r["game_slug"], r["post_id"]): r
        for r in csv.DictReader(open(PROC / "stance_labels_gated_key.csv"))
    }

    pairs = []
    unlabeled = 0
    bad = []
    for r in gold_rows:
        g = norm(r["LABEL"])
        if g is None:
            unlabeled += 1
            continue
        if g not in CLASSES:
            bad.append((r["post_id"], r["LABEL"]))
            continue
        k = key[(r["game_slug"], r["post_id"])]
        pairs.append((g, k["pred"], k["pred_confidence"]))

    if bad:
        print("unrecognized labels (expected home/away/info/none):")
        for pid, lab in bad:
            print(f"  {pid}  {lab!r}")
        return
    if unlabeled:
        print(f"{unlabeled} of {len(gold_rows)} rows still unlabeled -- "
              "fill in the LABEL column, then re-run.")
        if not pairs:
            return
        print(f"scoring the {len(pairs)} labeled so far:\n")

    n = len(pairs)
    acc = sum(g == p for g, p, _ in pairs) / n
    print(f"n = {n}")
    print(f"accuracy = {acc:.3f}   (hybrid-query set: 0.760)")

    # Per-class P/R/F1 and macro F1.
    f1s = []
    print(f"\n{'class':6s} {'n_gold':>6s} {'n_pred':>6s} {'prec':>6s} {'rec':>6s} {'F1':>6s}")
    for c in CLASSES:
        tp = sum(g == c and p == c for g, p, _ in pairs)
        fp = sum(g != c and p == c for g, p, _ in pairs)
        fn = sum(g == c and p != c for g, p, _ in pairs)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        print(f"{c:6s} {tp + fn:6d} {tp + fp:6d} {prec:6.3f} {rec:6.3f} {f1:6.3f}")
    print(f"\nmacro F1 = {sum(f1s) / len(f1s):.3f}   (hybrid-query set: 0.760)")

    print("\nconfusion (rows = gold, cols = pred)")
    cm = Counter((g, p) for g, p, _ in pairs)
    print(f"{'':6s}" + "".join(f"{c:>6s}" for c in CLASSES))
    for g in CLASSES:
        print(f"{g:6s}" + "".join(f"{cm[(g, p)]:6d}" for p in CLASSES))

    # (2) The number gamma depends on: among posts with a true side, how often
    # did the classifier pick the right side (ignoring non-stance confusions)?
    both = [(g, p) for g, p, _ in pairs if g in STANCE and p in STANCE]
    if both:
        right = sum(g == p for g, p in both)
        print(f"\ndirectional accuracy on stance = {right}/{len(both)} "
              f"= {right / len(both):.3f}   (hybrid-query set: 61/62)")

    # (3) Over-assignment and its symmetry.
    gold_stance = sum(g in STANCE for g, _, _ in pairs)
    pred_stance = sum(p in STANCE for _, p, _ in pairs)
    print(f"\nstance rate: gold {gold_stance / n:.1%} | pred {pred_stance / n:.1%}"
          f"   (hybrid-query set: gold 41%, pred 58%)")
    false_stance = Counter(p for g, p, _ in pairs if g not in STANCE and p in STANCE)
    tot_fs = sum(false_stance.values())
    if tot_fs:
        print(f"false stance: {tot_fs} posts -> "
              f"home {false_stance['home']}, away {false_stance['away']}"
              "   (symmetric dilutes stance_skew; asymmetric biases gamma)")
    else:
        print("false stance: none")

    # Accuracy by confidence, to confirm the earlier finding that confidence
    # is not a usable precision lever here.
    byc = defaultdict(list)
    for g, p, c in pairs:
        byc[c].append(g == p)
    print("\naccuracy by predicted confidence")
    for c in ("high", "medium", "low"):
        v = byc.get(c, [])
        if v:
            print(f"  {c:6s} {sum(v):2d}/{len(v):2d} = {sum(v) / len(v):.3f}")


if __name__ == "__main__":
    main()
