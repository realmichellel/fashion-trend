"""Metrics for multi-label predictions against RichWear's photo-level labels."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def class_groups(classes: list[str]) -> dict[str, str]:
    """RichWear's classes.txt order: 5 patterns, 12 colors, 24 categories."""
    return {c: ("pattern" if i < 5 else "color" if i < 17 else "category") for i, c in enumerate(classes)}


def per_class_metrics(y_true: np.ndarray, scores: pd.DataFrame, classes: list[str],
                      top_choice: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per class: positives, prevalence, average precision (AP), and optionally precision / recall / F1
    of the top-choice predictions. AP is threshold-free; a random ranking scores AP = prevalence.
    Classes the model cannot predict (no score column) get AP = NaN and are reported as not covered."""
    groups = class_groups(classes)
    rows = []
    for k, c in enumerate(classes):
        y = y_true[:, k]
        r = {"class": c, "group": groups[c], "positives": int(y.sum()), "prevalence": float(y.mean())}
        covered = c in scores.columns and y.sum() > 0
        r["AP"] = float(average_precision_score(y, scores[c].to_numpy())) if covered else np.nan
        if top_choice is not None and c in top_choice.columns:
            p = top_choice[c].to_numpy()
            tp = int((p & y).sum())
            r["precision"] = tp / p.sum() if p.sum() else np.nan
            r["recall"] = tp / y.sum() if y.sum() else np.nan
            r["F1"] = (2 * r["precision"] * r["recall"] / (r["precision"] + r["recall"])
                       if tp else 0.0)
        rows.append(r)
    return pd.DataFrame(rows)


def group_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean AP per group (and chance level = mean prevalence over the same classes)."""
    m = metrics.dropna(subset=["AP"])
    agg = {"classes": ("class", "count"), "mAP": ("AP", "mean"), "chance_mAP": ("prevalence", "mean")}
    if "F1" in m:
        agg["mean_F1"] = ("F1", "mean")
    out = m.groupby("group").agg(**agg)
    out.loc["all"] = [len(m), m["AP"].mean(), m["prevalence"].mean()] + ([m["F1"].mean()] if "F1" in m else [])
    return out.reindex(["category", "color", "pattern", "all"])
