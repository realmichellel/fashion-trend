"""Label trends over RichWear's 12 collection rounds.

Time structure: rounds 1-4 = 2017, 5-8 = 2018, 9-12 = 2019; within a year: late March, late July,
late October, late December (two-week upload windows). Seasons differ a lot (coats in December), so a
trend is always measured by comparing the SAME season across years.

Share of a label in a round = mean predicted probability over that round's photos (the head is
calibrated on the verified photos to ~1 percentage point per class, better than counting
photos above a threshold). The share of women's/men's photos changes between rounds (58-68% women),
which alone would move labels like Skirt; shares are therefore standardized to a fixed gender mix.

Trend = average yearly change in percentage points, same season: for each season the slope over
2017-2019, averaged over the 4 seasons. (With three equally spaced years the least-squares slope is
(2019 - 2017) / 2.) Uncertainty: bootstrap of photos within each (round, gender) group; p-values are
Benjamini-Hochberg corrected over the labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEASONS = ["Mar", "Jul", "Oct", "Dec"]
YEARS = [2017, 2018, 2019]


def round_info(snapshot) -> pd.DataFrame:
    s = np.asarray(snapshot)
    return pd.DataFrame({"snapshot": s, "year": 2017 + (s - 1) // 4,
                         "season": np.array(SEASONS)[(s - 1) % 4]})


def stratum_means(probs: np.ndarray, snapshot: np.ndarray, gender: np.ndarray, rng=None, n_boot: int = 0):
    """Mean probability per (snapshot, gender). Returns dict {(snap, gender): (n_classes,) or (n_boot, n_classes)}.
    With n_boot > 0, each stratum is resampled with replacement n_boot times (multinomial weights)."""
    out = {}
    for key in sorted(set(zip(snapshot.tolist(), gender.tolist()))):
        rows = np.flatnonzero((snapshot == key[0]) & (gender == key[1]))
        p = probs[rows].astype(np.float64)
        if n_boot:
            w = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=n_boot) / len(rows)
            out[key] = w @ p
        else:
            out[key] = p.mean(0)
    return out


def shares(means: dict, gender_weights: dict) -> np.ndarray:
    """Gender-standardized share per snapshot: (..., 12, n_classes) with snapshots 1..12 in order.
    gender_weights e.g. {"WOMEN": 0.65, "MEN": 0.35}; a single gender -> {"WOMEN": 1.0}."""
    snaps = range(1, 13)
    return np.stack([sum(w * means[(s, g)] for g, w in gender_weights.items()) for s in snaps], axis=-2)


def yearly_slope(share: np.ndarray) -> np.ndarray:
    """share (..., 12, C) -> average same-season yearly change (..., C): mean over seasons of (2019 - 2017) / 2."""
    first, last = share[..., 0:4, :], share[..., 8:12, :]
    return ((last - first) / 2).mean(-2)


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    out = np.empty_like(q)
    out[order] = q
    return out


def label_trends(probs: np.ndarray, classes: list[str], snapshot: np.ndarray, gender: np.ndarray,
                 groups: dict[str, dict], n_boot: int = 2000, seed: int = 0):
    """For each gender grouping (e.g. {"all": {"WOMEN": .65, "MEN": .35}, "women": {"WOMEN": 1.0}, ...}):
    returns (shares_long, trends) DataFrames. Shares in %, slopes in percentage points per year."""
    rng = np.random.default_rng(seed)
    point = stratum_means(probs, snapshot, gender)
    boot = stratum_means(probs, snapshot, gender, rng=rng, n_boot=n_boot)
    info = round_info(np.arange(1, 13))
    share_rows, trend_rows = [], []
    for name, weights in groups.items():
        sh = shares(point, weights) * 100                      # (12, C)
        sh_b = shares(boot, weights) * 100                     # (B, 12, C)
        for k, c in enumerate(classes):
            share_rows.append(pd.DataFrame({**info, "group": name, "label": c, "share": sh[:, k],
                                            "lo": np.percentile(sh_b[:, :, k], 2.5, 0),
                                            "hi": np.percentile(sh_b[:, :, k], 97.5, 0)}))
        slope, slope_b = yearly_slope(sh), yearly_slope(sh_b)  # (C,), (B, C)
        p = np.minimum(1, 2 * np.minimum((slope_b <= 0).mean(0), (slope_b >= 0).mean(0)))
        p = np.maximum(p, 1 / n_boot)
        # consistency: in how many of the 8 same-season year-to-year steps does the share move with the trend
        steps = np.concatenate([sh[4:8] - sh[0:4], sh[8:12] - sh[4:8]])  # (8, C)
        agree = (np.sign(steps) == np.sign(slope)).sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):  # labels never seen (e.g. patterns in uploader tags)
            rel = slope / sh.mean(0)
        trend_rows.append(pd.DataFrame({
            "group": name, "label": classes, "mean_share": sh.mean(0), "slope": slope,
            "lo": np.percentile(slope_b, 2.5, 0), "hi": np.percentile(slope_b, 97.5, 0),
            "rel_per_year": rel, "share_2017": sh[0:4].mean(0), "share_2019": sh[8:12].mean(0),
            "steps_agree": agree, "p": p, "q": bh(p)}))
    return pd.concat(share_rows, ignore_index=True), pd.concat(trend_rows, ignore_index=True)
