"""Repair data/raw-data/nba_games_all.json and nba_games_sample.json.

On 2026-12-13 the collection notebook was re-run. Cells 9 and 11 are not behind the
COLLECT guard, so they rebuilt the game universe from the live Gamma API and rewrote
both files. Two things broke:

  1. The universe is paged as the 2000 most recent closed NBA events. Four days of new
     games had pushed the oldest 18 of ours out of that window, so they vanished, and 12
     of them appear in games_clean.csv.
  2. nba_games_sample.json takes every Nth usable game. With a shifted universe that
     selected a different 300 games, overlapping the collected set by 8.

Nothing downstream was damaged: x_posts.jsonl, collected_slugs.txt, price_snapshots.json,
collection_meta.jsonl and both processed CSVs are untouched from 12/9.

The fix needs no paid calls:

  - Gamma serves events by slug, so the missing games are fetched back individually.
  - price_snapshots.json records the original 300 sampled slugs in order, so the sample
    is rebuilt from it rather than re-derived by position.

Run from the repo root. Idempotent.
"""
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path("data/raw-data")
PROC = Path("data/processed-data")
GAMMA = "https://gamma-api.polymarket.com/events"
GAME_SLUG = re.compile(r"^nba-([a-z]{2,3})-([a-z]{2,3})-(\d{4}-\d{2}-\d{2})$")


def get_json(url, tries=3):
    """Accept header is not optional; Gamma returns 406 without it."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "dsan5000-project/1.0",
                      "Accept": "application/json"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.load(response)
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(3)


def moneyline_market(event):
    best = None
    for market in event.get("markets") or []:
        question = market.get("question") or ""
        if " vs. " in question and ":" not in question:
            if best is None or (market.get("volumeNum") or 0) > (best.get("volumeNum") or 0):
                best = market
    return best


def json_field(market, key):
    try:
        return json.loads(market.get(key) or "[]")
    except Exception:
        return []


def record(event):
    """Identical schema to cell 9 of the collection notebook."""
    match = GAME_SLUG.match(event.get("slug") or "")
    if not match:
        return None
    away, home, date = match.groups()
    moneyline = moneyline_market(event)
    if not moneyline:
        return None
    prices = json_field(moneyline, "outcomePrices")
    return {
        "slug": event["slug"],
        "away": away,
        "home": home,
        "date": date,
        "tip": event.get("endDate"),
        "question": moneyline.get("question"),
        "volume": float(moneyline.get("volumeNum") or 0),
        "outcomes": json_field(moneyline, "outcomes"),
        "prices": prices,
        "tokens": json_field(moneyline, "clobTokenIds"),
        "settled": sorted(prices) == ["0", "1"],
    }


def main():
    games = json.load(open(RAW / "nba_games_all.json"))
    by_slug = {g["slug"]: g for g in games}

    snapshot_slugs = [s["slug"] for s in json.load(open(RAW / "price_snapshots.json"))]
    collected = set(open(RAW / "collected_slugs.txt").read().split())
    clean = pd.read_csv(PROC / "games_clean.csv")

    needed = set(snapshot_slugs) | collected | set(clean["slug"])
    missing = sorted(needed - set(by_slug))
    print(f"universe on disk: {len(games)} games | needed: {len(needed)} | missing: {len(missing)}")

    recovered, failed = 0, []
    for slug in missing:
        url = GAMMA + "?" + urllib.parse.urlencode({"slug": slug})
        events = get_json(url)
        rec = record(events[0]) if events else None
        if rec is None:
            failed.append(slug)
            print(f"  FAILED {slug}")
        else:
            by_slug[slug] = rec
            recovered += 1
            print(f"  recovered {slug}  settled={rec['settled']}  volume={rec['volume']:,.0f}")
        time.sleep(0.2)

    # Newest first, matching the order the notebook's pagination produced.
    merged = sorted(by_slug.values(), key=lambda g: g["date"], reverse=True)
    (RAW / "nba_games_all.json").write_text(json.dumps(merged, indent=1))

    # Rebuild the sample from the slugs actually priced on 12/9, in their original
    # order. Do not re-derive it by position, which is what broke it.
    sample = [by_slug[s] for s in snapshot_slugs if s in by_slug]
    (RAW / "nba_games_sample.json").write_text(json.dumps(sample, indent=1))

    print(f"\nrecovered {recovered}, failed {len(failed)}")
    print(f"nba_games_all.json:    {len(merged)} games")
    print(f"nba_games_sample.json: {len(sample)} games (of {len(snapshot_slugs)} priced)")

    still = sorted(set(clean["slug"]) - set(by_slug))
    print(f"\ngames_clean slugs now present: {len(clean) - len(still)}/{len(clean)}")
    if still:
        print("  STILL MISSING:", still)

    # Volumes drift as markets trade; for settled games they should be frozen. Compare
    # against the values cleaning stored on 12/9 to confirm the recovery is faithful.
    check = clean[clean["slug"].isin(missing)][["slug", "volume"]]
    if len(check):
        print("\nvolume check against games_clean (recovered games only):")
        for _, row in check.iterrows():
            now = by_slug.get(row["slug"], {}).get("volume")
            flag = "ok" if now is not None and abs(now - row["volume"]) < 1 else "DIFFERS"
            print(f"  {row['slug']}  stored {row['volume']:>12,.0f}  now "
                  f"{now if now is None else f'{now:>12,.0f}'}  {flag}")


if __name__ == "__main__":
    main()
