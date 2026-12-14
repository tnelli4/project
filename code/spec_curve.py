"""Specification curve analysis for the efficiency regression.

Runs every defensible combination of analytic choices for

    home_win ~ price + stance_skew (+ controls, + team fixed effects)

and reports the whole distribution of gamma instead of one preferred cell.
Joint inference follows Simonsohn, Simmons & Nelson (2020): permute stance_skew
under the sharp null, rebuild the entire curve, and compare the observed median
effect against the null distribution of medians.

Used by technical-details/supervised-learning/main.ipynb.
"""
import itertools
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

GRID = dict(
    threshold=[3, 5, 8, 12],
    weight=["unweighted", "weighted"],
    fe=["no FE", "home FE", "home+away FE"],
    price=["T-24h", "T-12h", "T-1h"],
    controls=["no controls", "controls"],
    sample=["all games", "drop both_ambiguous", "drop censored", "drop hybrid"],
    estimator=["LPM", "logit"],
)

# The specification fixed on 12/9, before any of this was run.
PRIMARY = dict(threshold=3, weight="weighted", fe="home+away FE", price="T-24h",
               controls="controls", sample="all games", estimator="LPM")

PRICE = {"T-24h": "logit_p_home_24h", "T-12h": "logit_p_home_12h", "T-1h": "logit_p_home_1h"}
CTRL = ["hours_covered", "cens", "both_amb", "log_volume"]


def prepare(games):
    """Analysis universe: a T-24h price and a defined stance_skew.

    Games with no stance posts have an undefined stance_skew and cannot enter any
    specification, since every threshold is >=3. They are dropped here rather than
    filtered per-spec so the permutation pool matches the analysis universe, since leaving
    them in lets the null shuffle undefined values into samples that never held them.
    """
    g = games[games["p_home_24h"].notna() & games["stance_skew"].notna()].copy()
    g["both_amb"] = (g["both_ambiguous"] == True).astype(int)
    g["cens"] = (g["censored"] == True).astype(int)
    g["hours_covered"] = g["hours_covered"].fillna(g["hours_covered"].median())
    return g


def design(g, spec):
    """(y, X, cluster groups, weights, stance column index), or None if infeasible."""
    d = g[g["n_stance"] >= spec["threshold"]]
    if spec["sample"] == "drop both_ambiguous":
        d = d[d["both_amb"] == 0]
    elif spec["sample"] == "drop censored":
        d = d[d["cens"] == 0]
    elif spec["sample"] == "drop hybrid":
        d = d[~d["hybrid_query"]]

    price = PRICE[spec["price"]]
    d = d[d[price].notna()]
    if spec["price"] == "T-1h":
        d = d[~d["settled_at_1h"]]            # settlement prices, not pre-game ones
    if len(d) < 40:
        return None

    parts = [pd.Series(1.0, index=d.index, name="const"), d[price], d["stance_skew"]]
    if spec["controls"] == "controls":
        parts += [d[c] for c in CTRL]
    if spec["fe"] in ("home FE", "home+away FE"):
        parts.append(pd.get_dummies(d["home"], prefix="h", drop_first=True, dtype=float))
    if spec["fe"] == "home+away FE":
        parts.append(pd.get_dummies(d["away"], prefix="a", drop_first=True, dtype=float))

    X = pd.concat(parts, axis=1)
    X = X.loc[:, (X.nunique() > 1) | (X.columns == "const")]   # subsetting makes some constant
    if np.linalg.matrix_rank(X.values) < X.shape[1]:
        return None
    w = d["n_stance"].to_numpy(float) if spec["weight"] == "weighted" else np.ones(len(d))
    return (d["home_win"].to_numpy(float), X.to_numpy(float), d["home"].to_numpy(),
            w, list(X.columns).index("stance_skew"))


def ols_cluster(y, X, groups, w, j):
    """WLS coefficient and cluster-robust SE for column j."""
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    bread = np.linalg.pinv(Xw.T @ Xw)
    b = bread @ (Xw.T @ yw)
    u = yw - Xw @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    for grp in np.unique(groups):
        m = groups == grp
        s = Xw[m].T @ u[m]
        meat += np.outer(s, s)
    G, n, k = len(np.unique(groups)), len(y), X.shape[1]
    if G <= 1 or n <= k:
        return np.nan, np.nan
    V = bread @ meat @ bread * (G / (G - 1)) * ((n - 1) / (n - k))
    return b[j], np.sqrt(max(V[j, j], 0))


def logit_ame(beta, V, X, w, j):
    """Weighted average marginal effect of column j, with a delta-method SE.

    Not statsmodels' get_margeff: that ignores the weights ("weights are not taken
    into account by margeff"), which would average the per-game effects uniformly
    even in the weighted specifications.
    """
    p = 1.0 / (1.0 + np.exp(-(X @ beta)))
    d = p * (1 - p)
    sw = w.sum()
    ame = float(np.sum(w * beta[j] * d) / sw)
    # d(AME)/d(beta_k), holding the logistic chain rule
    grad = (w * beta[j] * d * (1 - 2 * p)) @ X / sw
    grad[j] += float(np.sum(w * d) / sw)
    var = float(grad @ V @ grad)
    return ame, np.sqrt(var) if var > 0 else np.nan


def fit_one(y, X, groups, w, j, estimator):
    """Effect on the probability scale, so LPM and logit are directly comparable."""
    if estimator == "LPM":
        return ols_cluster(y, X, groups, w, j)
    try:
        # statsmodels warns that cov_type is "not fully supported" with var_weights.
        # Checked: coefficients and clustered SEs match freq_weights to machine
        # precision here, because the sandwich is built from score contributions and
        # does not depend on how the weights are interpreted.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w).fit(
                cov_type="cluster", cov_kwds={"groups": groups})
        if not np.isfinite(m.params).all() or abs(m.params[j]) > 20:
            return np.nan, np.nan                      # quasi-separation
        return logit_ame(np.asarray(m.params), np.asarray(m.cov_params()), X, w, j)
    except Exception:
        return np.nan, np.nan


def run_curve(g):
    keys = list(GRID)
    rows = []
    for combo in itertools.product(*(GRID[k] for k in keys)):
        spec = dict(zip(keys, combo))
        d = design(g, spec)
        if d is None:
            continue
        est, se = fit_one(*d, spec["estimator"])
        if not np.isfinite(est) or not np.isfinite(se) or se == 0:
            continue
        rows.append({**spec, "estimate": est, "se": se, "n": len(d[0]),
                     "lo": est - 1.96 * se, "hi": est + 1.96 * se,
                     "sig": abs(est) > 1.96 * se})
    return pd.DataFrame(rows)


def permutation_test(g, n_perm=500, seed=5000):
    """Joint p for the curve. LPM specs only, via Frisch-Waugh.

    Everything except stance_skew is fixed across permutations, so each spec's
    projector is built once; a draw then costs two matrix-vector products.
    """
    rng = np.random.default_rng(seed)
    keys = [k for k in GRID if k != "estimator"]
    specs, idxs = [], []
    for combo in itertools.product(*(GRID[k] for k in keys)):
        spec = dict(zip(keys, combo), estimator="LPM")
        d = design(g, spec)
        if d is None:
            continue
        y, X, _, w, j = d
        sw = np.sqrt(w)
        Z = np.delete(X, j, axis=1) * sw[:, None]
        A = np.linalg.pinv(Z.T @ Z) @ Z.T
        yw = y * sw
        specs.append(dict(Z=Z, A=A, sw=sw, y_t=yw - Z @ (A @ yw)))

        mask = g["n_stance"] >= spec["threshold"]
        if spec["sample"] == "drop both_ambiguous":  mask &= g["both_amb"] == 0
        elif spec["sample"] == "drop censored":      mask &= g["cens"] == 0
        elif spec["sample"] == "drop hybrid":        mask &= ~g["hybrid_query"]
        mask &= g[PRICE[spec["price"]]].notna()
        if spec["price"] == "T-1h":
            mask &= ~g["settled_at_1h"]
        idxs.append(np.where(mask.to_numpy())[0])

    def curve_of(stance):
        out = np.empty(len(specs))
        for i, (sp, idx) in enumerate(zip(specs, idxs)):
            s = stance[idx] * sp["sw"]
            s_t = s - sp["Z"] @ (sp["A"] @ s)
            d = s_t @ s_t
            out[i] = (s_t @ sp["y_t"]) / d if d > 1e-12 else np.nan
        return out

    stance = g["stance_skew"].to_numpy(float)
    obs = curve_of(stance)
    obs_med, obs_pos = np.nanmedian(obs), np.nanmean(obs > 0)

    null_med = np.empty(n_perm)
    null_pos = np.empty(n_perm)
    for b in range(n_perm):
        c = curve_of(rng.permutation(stance))
        null_med[b], null_pos[b] = np.nanmedian(c), np.nanmean(c > 0)

    return dict(n_specs=len(specs), n_perm=n_perm,
                median=obs_med, share_positive=obs_pos,
                null_median=float(np.median(null_med)),
                p_median=float(np.mean(np.abs(null_med) >= abs(obs_med))),
                p_share=float(np.mean(null_pos >= obs_pos)))


def plot_curve(curve, joint_p=None, palette=None):
    """Two panels: sorted estimates on top, the choices behind each underneath."""
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    p = dict(surface="#fcfcfb", ink="#0b0b0b", muted="#52514e",
             sig="#2a78d6", nonsig="#8a8784", faint="#e8e8e4")
    p.update(palette or {})

    c = curve.sort_values("estimate").reset_index(drop=True)
    x = np.arange(len(c))
    sig = c["sig"].to_numpy()
    rows = [(k, v) for k in GRID for v in GRID[k]]

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(11.5, 8.4), facecolor=p["surface"], sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.9], "hspace": 0.05})
    fig.subplots_adjust(top=0.88, left=0.30, right=0.98, bottom=0.06)

    ax0.axhline(0, color=p["ink"], lw=1, zorder=3)
    for mask, col in [(~sig, p["nonsig"]), (sig, p["sig"])]:
        ax0.vlines(x[mask], c.lo[mask], c.hi[mask], color=col, lw=0.45, alpha=0.5)
        ax0.scatter(x[mask], c.estimate[mask], s=3.5, color=col, lw=0, zorder=4)

    med = c["estimate"].median()
    ax0.axhline(med, color=p["ink"], lw=1, ls=":", zorder=3)
    ax0.text(len(c) * 0.004, med + 0.012, f"median {med:+.3f}", fontsize=8.5, color=p["ink"])

    m = np.ones(len(c), bool)
    for k, v in PRIMARY.items():
        m &= (c[k] == v).to_numpy()
    if m.any():
        i = int(np.where(m)[0][0])
        pp = 2 * (1 - norm.cdf(abs(c.estimate[i] / c.se[i])))
        ax0.scatter([i], [c.estimate[i]], s=90, facecolor="none", edgecolor=p["ink"],
                    lw=1.4, zorder=6)
        ax0.annotate(f"pre-committed spec\n{c.estimate[i]:+.3f}, p={pp:.3f}",
                     xy=(i, c.estimate[i]),
                     xytext=(i - len(c) * 0.20, c.estimate[i] + 0.30),
                     fontsize=8.5, color=p["ink"], ha="left",
                     arrowprops=dict(arrowstyle="-", color=p["ink"], lw=0.9))

    ax0.set_ylabel("effect on P(home win), price held fixed", fontsize=9, color=p["muted"])
    head = (f"{len(c):,} specifications    {100*(c.estimate>0).mean():.0f}% positive    "
            f"{100*sig.mean():.0f}% individually significant")
    if joint_p is not None:
        head += f"    joint permutation p = {joint_p:.3f}"
    ax0.text(0.0, 1.02, head, transform=ax0.transAxes, fontsize=8.5, color=p["muted"])

    labels, ypos = [], []
    for yi, (k, v) in enumerate(rows):
        y = len(rows) - yi - 1
        on = (c[k] == v).to_numpy()
        ax1.scatter(x[on], np.full(on.sum(), y), s=2.2,
                    color=np.where(sig[on], p["sig"], p["nonsig"]), lw=0)
        labels.append(f"n_stance >= {v}" if isinstance(v, int) else str(v))
        ypos.append(y)
    ax1.set_yticks(ypos)
    ax1.set_yticklabels(labels, fontsize=7.5, color=p["muted"])
    ax1.set_ylim(-1, len(rows))
    ax1.set_xlim(-len(c) * 0.01, len(c) * 1.01)
    ax1.set_xlabel("specifications, ordered by estimate", fontsize=9, color=p["muted"])

    for ax in (ax0, ax1):
        ax.set_facecolor(p["surface"])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, colors=p["muted"], labelsize=8)
        ax.grid(False)
    ax0.grid(True, axis="y", color=p["faint"], lw=0.8)
    ax0.set_axisbelow(True)

    # Group names in figure coords; the option labels are long enough that anything
    # axis-relative collides with them.
    inv = fig.transFigure.inverted()
    start = 0
    for k in GRID:
        n = len(GRID[k])
        top, bot = len(rows) - start - 0.5, len(rows) - start - n - 0.5
        ax1.plot([-len(c) * 0.008] * 2, [bot, top], color=p["faint"], lw=3,
                 solid_capstyle="butt", clip_on=False)
        yf = inv.transform(ax1.transData.transform((0, (top + bot) / 2)))[1]
        fig.text(0.035, yf, k, fontsize=8.5, color=p["ink"], va="center", ha="left")
        start += n

    fig.suptitle("Every defensible way to run this regression",
                 fontsize=13, color=p["ink"], x=0.02, ha="left", y=0.98)
    fig.text(0.02, 0.935,
             "Each column is one complete specification. "
             "Blue = 95% interval excludes zero.",
             fontsize=9, color=p["muted"])
    return fig
