"""Standalone figures for the non-technical report.

The technical pages render their own figures inside the notebooks. The report needs
simpler versions with plain-language labels, so they are built here and written to
report/figures/. Run from the repo root.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.proportion import proportion_confint

PROC = Path("data/processed-data")
RAW = Path("data/raw-data")
OUT = Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)

SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
ACCENT, FAINT = "#2a78d6", "#e8e8e4"
SECOND = "#eb6834"


def calibration():
    g = pd.read_csv(PROC / "games_clean.csv")
    g = g[g["eligible"] & g["p_home_24h"].notna()].copy()
    g["bin"] = pd.qcut(g["p_home_24h"], 5)

    rows = []
    for b, s in g.groupby("bin", observed=True):
        k, n = int(s["home_win"].sum()), len(s)
        lo, hi = proportion_confint(k, n, method="wilson")
        rows.append(dict(pred=s["p_home_24h"].mean(), actual=k / n, lo=lo, hi=hi, n=n))
    cal = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.2, 5.2), facecolor=SURFACE)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls="--", zorder=1)
    ax.vlines(cal["pred"], cal["lo"], cal["hi"], color=ACCENT, lw=2.5, zorder=2)
    ax.plot(cal["pred"], cal["actual"], "o", ms=11, color=ACCENT,
            mec=SURFACE, mew=2.5, zorder=3)

    for _, r in cal.iterrows():
        ax.text(r["pred"], r["hi"] + 0.035, f"{int(r['n'])} games", ha="center",
                fontsize=8.5, color=MUTED)

    ax.set_xlim(0.12, 0.95)
    ax.set_ylim(0.08, 0.95)
    ax.set_xticks(np.arange(0.2, 0.95, 0.1))
    ax.set_yticks(np.arange(0.2, 0.95, 0.1))
    ax.set_xticklabels([f"{int(v*100)}%" for v in np.arange(0.2, 0.95, 0.1)])
    ax.set_yticklabels([f"{int(v*100)}%" for v in np.arange(0.2, 0.95, 0.1)])
    ax.set_xlabel("what the market said the home team's chances were",
                  fontsize=10, color=MUTED)
    ax.set_ylabel("how often the home team actually won", fontsize=10, color=MUTED)
    ax.set_facecolor(SURFACE)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    ax.grid(True, color=FAINT, lw=0.8)
    ax.set_axisbelow(True)

    fig.suptitle("The market was right about as often as it claimed to be",
                 fontsize=13, color=INK, x=0.02, ha="left", y=0.99)
    fig.text(0.02, 1 - 0.36 / fig.get_figheight(),
             "Games grouped into five bands by price. The dashed line is where a perfect "
             "market would sit; bars show the range each result could reasonably land in.",
             fontsize=9, color=MUTED, ha="left", va="top")
    fig.savefig(OUT / "calibration.png", dpi=150, bbox_inches="tight",
                facecolor=SURFACE)
    print(f"wrote {OUT/'calibration.png'}")
    print(cal.round(3).to_string(index=False))


def crowd_vs_market():
    """Finding 2: the crowd tracks the market, so of course it tracks outcomes."""
    g = pd.read_csv(PROC / "games_clean.csv")
    g = g[g["eligible"] & g["p_home_24h"].notna()].copy()
    bands = ["all away", "lean away", "split", "lean home", "all home"]
    g["band"] = pd.cut(g["stance_skew"], [-1.01, -0.5, -0.15, 0.15, 0.5, 1.01],
                       labels=bands)
    t = (g.groupby("band", observed=True)
           .agg(n=("home_win", "size"), won=("home_win", "mean"),
                price=("p_home_24h", "mean")))

    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7.6, 4.6), facecolor=SURFACE)
    ax.plot(x, t["price"], "s--", color=SECOND, lw=2, ms=8, mec=SURFACE, mew=1.5,
            label="what the market said beforehand")
    ax.plot(x, t["won"], "o-", color=ACCENT, lw=2.5, ms=10, mec=SURFACE, mew=2,
            label="how often the home team won")

    # Only the end points are labelled; the lines converge on the left and inline
    # labels collide there.
    ax.text(x[-1] + 0.08, t["won"].iloc[-1], f"{t['won'].iloc[-1]:.0%}",
            va="center", fontsize=9.5, color=ACCENT)
    ax.text(x[-1] + 0.08, t["price"].iloc[-1], f"{t['price'].iloc[-1]:.0%}",
            va="center", fontsize=9.5, color=SECOND)
    ax.text(x[0] - 0.08, t["won"].iloc[0], f"{t['won'].iloc[0]:.0%}",
            va="center", ha="right", fontsize=9.5, color=ACCENT)

    ax.set_xlim(-0.55, len(x) - 0.3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n({n} games)" for b, n in zip(bands, t["n"])],
                       fontsize=9, color=MUTED)
    ax.set_ylim(0.30, 0.88)
    ax.set_yticks(np.arange(0.4, 0.85, 0.1))
    ax.set_yticklabels([f"{int(v*100)}%" for v in np.arange(0.4, 0.85, 0.1)])
    ax.set_xlabel("which way the crowd leaned on X", fontsize=10, color=MUTED)
    ax.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left")

    ax.set_facecolor(SURFACE)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    ax.grid(True, axis="y", color=FAINT, lw=0.8)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)

    fig.suptitle("The crowd and the market lean the same way",
                 fontsize=13, color=INK, x=0.02, ha="left", y=0.99)
    fig.text(0.02, 1 - 0.36 / fig.get_figheight(),
             "Games where fans backed the home team were also games the market "
             "already favoured it.",
             fontsize=9, color=MUTED, ha="left", va="top")
    fig.savefig(OUT / "crowd_vs_market.png", dpi=150, bbox_inches="tight",
                facecolor=SURFACE)
    print(f"wrote {OUT/'crowd_vs_market.png'}")
    print(t.round(3).to_string())


def effect_by_posts():
    """Finding 3: the effect is largest where the measure is least reliable."""
    g = pd.read_csv(PROC / "games_clean.csv")
    e = g[g["eligible"] & g["p_home_24h"].notna()].copy()
    e["t"] = pd.qcut(e["n_stance"], 3, labels=["fewest posts", "middle", "most posts"])

    rows = []
    for lab, d in e.groupby("t", observed=True):
        m = smf.ols("home_win ~ logit_p_home_24h + stance_skew", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d["home"].values})
        lo, hi = m.conf_int().loc["stance_skew"]
        rows.append(dict(
            lab=f"{lab}\n({int(d.n_stance.min())}-{int(d.n_stance.max())} posts, {len(d)} games)",
            est=m.params["stance_skew"] * 100, lo=lo * 100, hi=hi * 100))
    t = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.4, 4.3), facecolor=SURFACE)
    ax.axhline(0, color=INK, lw=1)
    ax.vlines(range(3), t["lo"], t["hi"], color=ACCENT, lw=2.5)
    ax.plot(range(3), t["est"], "o", ms=12, color=ACCENT, mec=SURFACE, mew=2.5)
    for i, v in enumerate(t["est"]):
        ax.text(i, t["hi"][i] + 1.2, f"{v:+.0f} pts", ha="center", fontsize=10, color=ACCENT)

    ax.set_xticks(range(3))
    ax.set_xticklabels(t["lab"], fontsize=9, color=MUTED)
    ax.set_ylabel("extra win chance for the crowd favourite\n(percentage points)",
                  fontsize=9.5, color=MUTED)
    ax.set_ylim(-16, 42)
    ax.set_facecolor(SURFACE)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    ax.grid(True, axis="y", color=FAINT, lw=0.8)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)

    fig.suptitle("The effect fades where the measurement is best",
                 fontsize=13, color=INK, x=0.02, ha="left", y=0.99)
    fig.text(0.02, 1 - 0.36 / fig.get_figheight(),
             "Games split into three groups by how many posts they attracted. "
             "A real signal should get stronger, not weaker.",
             fontsize=9, color=MUTED, va="top")
    fig.savefig(OUT / "effect_by_posts.png", dpi=150, bbox_inches="tight",
                facecolor=SURFACE)
    print(f"wrote {OUT/'effect_by_posts.png'}")
    print(t.round(1).to_string(index=False))


def forecast_scores():
    """Finding 4: nothing beats simply using the market price."""
    g = pd.read_csv(PROC / "games_clean.csv")
    e = g[g["eligible"] & g["p_home_24h"].notna()].copy()
    e["cens"] = (e["censored"] == True).astype(int)
    e["both_amb"] = (e["both_ambiguous"] == True).astype(int)
    e["hours_covered"] = e["hours_covered"].fillna(e["hours_covered"].median())
    y = e["home_win"].values

    def cv_brier(cols, model=None, n_rep=10):
        if model is None:   # `model or ...` calls __len__ on an unfitted forest
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        out = []
        for r in range(n_rep):
            cv = StratifiedKFold(5, shuffle=True, random_state=5000 + r)
            pr = cross_val_predict(model, e[cols], y, cv=cv, method="predict_proba")[:, 1]
            out.append(brier_score_loss(y, np.clip(pr, 1e-6, 1 - 1e-6)))
        return float(np.mean(out))

    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=10, random_state=5000)
    full = ["logit_p_home_24h", "stance_skew", "hours_covered", "cens",
            "both_amb", "log_volume"]
    scores = {
        "always predict 55%, the\nleague-wide home-win rate":
            brier_score_loss(y, np.full(len(e), y.mean())),
        "price + how much was posted,\nbut not which side":
            cv_brier(["logit_p_home_24h", "mention_share", "n_posts"]),
        "price + sentiment +\ndata-quality controls": cv_brier(full),
        "flexible model (random forest),\nall of the above": cv_brier(full, rf, n_rep=3),
        "a model fitted to the price": cv_brier(["logit_p_home_24h"]),
        "the market price, used as-is":
            brier_score_loss(y, e["p_home_24h"].values),
        "price + fan sentiment": cv_brier(["logit_p_home_24h", "stance_skew"]),
    }
    t = pd.Series(scores).sort_values(ascending=False)
    mkt = scores["the market price, used as-is"]

    fig, ax = plt.subplots(figsize=(9.0, 4.4), facecolor=SURFACE)
    ax.axvline(mkt, color=INK, lw=1.2, ls=":", zorder=1)
    ax.hlines(range(len(t)), mkt, t.values, color=FAINT, lw=2, zorder=2)
    ax.scatter(t.values, range(len(t)), s=85, color=ACCENT, zorder=3,
               edgecolor=SURFACE, linewidth=1.5)
    for i, v in enumerate(t.values):
        left = v < mkt
        ax.text(v + (-0.0013 if left else 0.0013), i, f"{v:.3f}", va="center",
                ha="right" if left else "left", fontsize=9, color=MUTED)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.index, fontsize=8.5, color=MUTED)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.set_xlim(0.2095, 0.2535)
    ax.set_xlabel("how far off the forecasts were on average (lower is better)",
                  fontsize=9.5, color=MUTED)
    ax.set_facecolor(SURFACE)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    ax.grid(True, axis="x", color=FAINT, lw=0.8)
    ax.grid(False, axis="y")
    ax.set_axisbelow(True)

    fig.suptitle("Nothing forecast better than the market price",
                 fontsize=13, color=INK, x=0.02, ha="left", y=0.99)
    fig.text(0.02, 1 - 0.36 / fig.get_figheight(),
             "Dotted line is the market price used as-is. Every model lands within a "
             "whisker of it, and the gaps are too small to be real.",
             fontsize=9, color=MUTED, va="top")
    fig.savefig(OUT / "forecast_scores.png", dpi=150, bbox_inches="tight",
                facecolor=SURFACE)
    print(f"wrote {OUT/'forecast_scores.png'}")
    print(t.round(4).to_string())


def label_confusion():
    """How the prompt's labels compare with mine, on the held-out posts."""
    a = pd.read_csv(RAW / "stance_labels.csv", dtype={"post_id": str})
    av = pd.read_csv(PROC / "stance_validation.csv", dtype={"post_id": str})
    A = a.merge(av[["post_id", "true", "pred"]], on="post_id")
    b = pd.read_csv(RAW / "stance_labels_gated.csv", dtype={"post_id": str})
    bk = pd.read_csv(PROC / "stance_labels_gated_key.csv", dtype={"post_id": str})
    b["true"] = b["LABEL"].fillna("none").str.lower()
    B = b.merge(bk[["post_id", "game_slug", "pred"]], on=["post_id", "game_slug"])
    cols = ["post_id", "split", "true", "pred"]
    gold = pd.concat([A[cols], B[cols]], ignore_index=True)
    te = gold[gold["split"] == "test"]

    keys = ["home", "away", "info", "none"]
    nice = ["rooting for\nhome", "rooting for\naway", "information", "neither"]
    cm = confusion_matrix(te["true"], te["pred"], labels=keys)

    fig, ax = plt.subplots(figsize=(7.0, 5.6), facecolor=SURFACE)
    fig.subplots_adjust(top=0.80)
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95"])
    ax.imshow(cm, cmap=ramp, vmin=0, vmax=cm.max())
    for i in range(4):
        for j in range(4):
            v = cm[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=14,
                    color=SURFACE if v > cm.max() * 0.55 else INK)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(nice, fontsize=9, color=MUTED)
    ax.set_yticklabels(nice, fontsize=9, color=MUTED)
    ax.set_xlabel("what the prompt called it", fontsize=10.5, color=INK, labelpad=10)
    ax.set_ylabel("what I labelled it", fontsize=10.5, color=INK, labelpad=10)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(False)

    fig.suptitle("Where the prompt and I disagreed",
                 fontsize=13, color=INK, x=0.02, ha="left", y=0.99)
    fig.text(0.02, 1 - 0.34 / fig.get_figheight(),
             "The 100 posts held back from prompt writing. Matches run down the "
             "diagonal.", fontsize=9, color=MUTED, va="top")
    fig.savefig(OUT / "label_confusion.png", dpi=150, bbox_inches="tight",
                facecolor=SURFACE)
    print(f"wrote {OUT/'label_confusion.png'}")
    print(pd.DataFrame(cm, index=keys, columns=keys).to_string())


if __name__ == "__main__":
    label_confusion()
    calibration()
    crowd_vs_market()
    effect_by_posts()
    forecast_scores()
