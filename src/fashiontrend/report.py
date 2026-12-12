"""Tables and figures for the report, built from outputs/experiments/runs.parquet.

Figures are sized for the ICML template (one column = 3.25 in, full width = 6.75 in) and saved
as PDF (for Overleaf) and PNG. Tables are saved as LaTeX (booktabs) and CSV.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

METHOD_LABEL = {"zeroshot": "Zero-shot", "probe": "Linear probe", "head": "Attention head"}
MODEL_LABEL = {"fashionclip": "FashionCLIP", "dinov2": "DINOv2"}
INPUT_LABEL = {"whole": "Whole photo", "box": "Box crop", "mask": "Masked garment", "mask+whole": "Masked + whole"}
GROUP_LABEL = {"category": "Category", "color": "Color", "pattern": "Pattern", "all": "All"}
GROUPS = ["category", "color", "pattern", "all"]
# Validated categorical colors (light surface).
METHOD_COLORS = {"zeroshot": "#6a4ce2", "probe": "#00b894", "head": "#ec4647"}
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL1, COL2 = 3.25, 6.75  # ICML column / full width (inches)


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.edgecolor": "#b3b3b3", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })


def save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")


# ---------------------------------------------------------------- tables

def final_runs(runs: pd.DataFrame, train_set: str = "main") -> pd.DataFrame:
    """Reported runs: zero-shot rows plus the per-seed runs (not the hyperparameter grid)."""
    grid = runs["grid"].fillna(False).astype(bool) if "grid" in runs else False
    return runs[(~grid) & runs.train_set.isin([train_set, "none"])]


def results_table(runs: pd.DataFrame, train_set: str = "main") -> pd.DataFrame:
    """One row per (method, model, input): test mAP per group, mean and std over seeds."""
    r = final_runs(runs, train_set)
    cols = [f"test_mAP_{g}" for g in GROUPS] + ["val_mAP"]
    agg = r.groupby(["method", "model", "input"])[cols].agg(["mean", "std", "count"])
    order = {"zeroshot": 0, "probe": 1, "head": 2}
    inp_order = {k: i for i, k in enumerate(INPUT_LABEL)}
    agg = agg.reset_index()
    agg["_o"] = [order[m] * 100 + (0 if mo == "fashionclip" else 10) + inp_order[i]
                 for m, mo, i in zip(agg.method, agg.model, agg.input)]
    return agg.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def recognition_table(t: pd.DataFrame, chance: dict, path: Path, caption: str, label: str) -> pd.DataFrame:
    """Compact results table: FashionCLIP per label group (Category / Color / Pattern / All) and DINOv2 All,
    one row per (method, input). Std over seeds is shown for the "All" columns only. Writes booktabs LaTeX
    (best mean per column in bold) and returns a readable DataFrame."""
    def get(method, model, inp, g):
        s = t[(t.method == method) & (t.model == model) & (t.input == inp)]
        if not len(s):
            return np.nan, np.nan
        return s[(f"test_mAP_{g}", "mean")].iloc[0], s[(f"test_mAP_{g}", "std")].iloc[0]

    cols = [("fashionclip", g) for g in GROUPS] + [("dinov2", "all")]
    rows = []
    for method in METHOD_LABEL:
        for inp in INPUT_LABEL:
            if (t.method == method).any() and ((t.method == method) & (t.input == inp)).any():
                rows.append((method, inp, [get(method, m, inp, g) for m, g in cols]))
    best = [np.nanmax([r[2][k][0] for r in rows]) for k in range(len(cols))]

    def fmt(m, s, show_std, tex=False, bold=False):
        if np.isnan(m):
            return "–"
        v = f"{m:.3f}"
        if tex and bold:
            v = f"\\textbf{{{v}}}"
        if show_std and not np.isnan(s):
            v += f"$_{{\\pm{s:.3f}}}$" if tex else f" ± {s:.3f}"
        return v

    names = ["Category", "Color", "Pattern", "All", "DINOv2 All"]
    df = pd.DataFrame([[METHOD_LABEL[me], INPUT_LABEL[i]] + [fmt(*v, show_std=g == "all") for v, (_, g) in zip(vals, cols)]
                       for me, i, vals in rows], columns=["Method", "Input"] + names)
    df.loc[len(df)] = ["Chance", ""] + [f"{chance[g]:.3f}" for g in GROUPS] + [f"{chance['all']:.3f}"]

    lines = [r"\begin{table*}[t]", r"\centering", r"\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\begin{tabular}{ll ccccc}", r"\toprule",
             r" & & \multicolumn{4}{c}{FashionCLIP} & DINOv2 \\ \cmidrule(lr){3-6} \cmidrule(lr){7-7}",
             r"Method & Input & Category & Color & Pattern & All & All \\", r"\midrule"]
    prev = None
    for me, i, vals in rows:
        if prev is not None and me != prev:
            lines.append(r"\midrule")
        cells = [fmt(*v, show_std=g == "all", tex=True, bold=np.isclose(v[0], b)) for v, (_, g), b in zip(vals, cols, best)]
        lines.append(" & ".join([METHOD_LABEL[me] if me != prev else "", INPUT_LABEL[i]] + cells) + r" \\")
        prev = me
    lines += [r"\midrule", " & ".join(["Chance", ""] + [f"{chance[g]:.3f}" for g in GROUPS] + [f"{chance['all']:.3f}"]) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return df


def simple_latex(df: pd.DataFrame, path: Path, caption: str, label: str, wide=False, float_fmt="{:.3f}"):
    env = "table*" if wide else "table"
    body = df.to_latex(index=False, escape=True, float_format=lambda x: float_fmt.format(x), column_format="l" + "r" * (df.shape[1] - 1))
    body = body.replace("\\toprule", "\\toprule").replace("\\begin{tabular}", "\\small\n\\begin{tabular}")
    text = f"\\begin{{{env}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n{body}\\end{{{env}}}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
