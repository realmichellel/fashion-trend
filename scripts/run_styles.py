#!/usr/bin/env python
"""Style discovery and style trends (see src/fashiontrend/styles.py and trends.py for the methods).

Item styles:   k-means per item type on FashionCLIP masked-garment embeddings; trend = share within the type.
Outfit styles: k-means on FashionCLIP outfit embeddings (run_stage.py embed --model fashionclip --input outfit);
               trend = share of photos.
Both use the unverified sample (1,667 photos per collection round).

  python scripts/run_styles.py     # -> outputs/trends/style_{assign,info,shares,trends}.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fashiontrend.embed import Embedder  # noqa: E402
from fashiontrend.styles import NOUN, choose_k, cluster, distinctive_words, reorder_by_size  # noqa: E402
from fashiontrend.trends import bh, label_trends  # noqa: E402
from fashiontrend.utils import get_device, load_config, resolve  # noqa: E402


def load_emb(emb_dir: Path, inp: str):
    return np.load(emb_dir / f"fashionclip_{inp}.npy"), pd.read_parquet(emb_dir / f"fashionclip_{inp}.index.parquet")


def style_names(kind, cw, sw):
    """Most distinctive color + shape word per cluster. The color is left out when the shape word
    already names it ("white sneakers"); a name already used in this type takes the next shape word."""
    names, used = [], set()
    for c, s in zip(cw, sw):
        for shape, _ in s:
            color = c[0][0]
            if kind == "outfit":
                name = f"{shape}, {color}"
            else:
                name = shape if any(w in shape.split() for w in color.split()) else f"{color} {shape}"
            if name not in used:
                break
        used.add(name)
        names.append(name)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sc = cfg["styles"]
    root = resolve(cfg["paths"]["outputs"])
    out = resolve(sc["out"])
    out.mkdir(parents=True, exist_ok=True)
    emb_dir = root / "embeddings"

    photos = pd.read_parquet(root / "photos.parquet")
    photos = photos[photos.verified_split.isna()][["photo_id", "snapshot", "gender"]].reset_index(drop=True)
    text = Embedder("fashionclip", cfg, get_device(cfg["device"]))
    enc = lambda prompts: text.encode_text(prompts)  # noqa: E731

    assign, info, shares, trends, stab_rows, centres = [], [], [], [], [], {}

    def run(kind, X, rows, candidates, color_prompts, shape_words, shape_prompts, weights):
        k, scores = choose_k(X, candidates, sc["stability_threshold"], n_init=sc["n_init"])
        ari = scores[k]
        print(f"{kind}: stability by k " + ", ".join(f"{kk}: {v:.2f}" for kk, v in scores.items()) + f" -> k={k}")
        stab_rows.append(pd.DataFrame({"kind": kind, "k": list(scores), "ari": list(scores.values()), "chosen": [kk == k for kk in scores]}))
        labels, C, sim = cluster(X, k, seed=cfg["seed"], n_init=sc["n_init"])
        labels, C = reorder_by_size(labels, C)
        centres[kind] = C  # saved so new photos (the demo) can be assigned to the nearest style
        sim = (X / np.linalg.norm(X.astype(np.float32), axis=1, keepdims=True) * C[labels]).sum(1)
        cw = distinctive_words(C, enc(color_prompts), sc["colors"] if kind != "outfit" else sc["outfit_colors"])
        sw = distinctive_words(C, enc(shape_prompts), shape_words)
        names = style_names(kind, cw, sw)
        ids = [f"{kind}:{j}" for j in range(k)]
        assign.append(rows.assign(kind=kind, cluster=labels, style=np.array(ids)[labels], sim=sim))
        info.append(pd.DataFrame({"kind": kind, "cluster": range(k), "style": ids, "name": names,
                                  "size": np.bincount(labels, minlength=k), "stability_ari": ari,
                                  "colors": [", ".join(w for w, _ in c) for c in cw],
                                  "shapes": [", ".join(w for w, _ in s) for s in sw]}))
        onehot = np.eye(k, dtype=np.float32)[labels]
        sh, tr = label_trends(onehot, ids, rows.snapshot.to_numpy(), rows.gender.to_numpy(), {"all": weights},
                              n_boot=sc["n_boot"], seed=cfg["seed"])
        shares.append(sh.assign(kind=kind))
        trends.append(tr.assign(kind=kind))
        print(f"{kind:14s} n={len(rows):6d} k={k:2d} stability ARI={ari:.2f}  " +
              " | ".join(f"{n} ({s / len(rows):.0%})" for n, s in zip(names, np.bincount(labels, minlength=k))))

    # ---- item styles (within type)
    emb, idx = load_emb(emb_dir, "mask")
    idx = idx[["photo_id", "garment_id", "parser_label", "n_fragments"]].reset_index().rename(columns={"index": "row"})
    idx = idx.merge(photos, on="photo_id")  # unverified sample only
    for kind in sc["item_types"]:
        rows = idx[idx.parser_label == kind]
        n_all = len(rows)
        rows = rows[rows.n_fragments <= sc["max_fragments"]].reset_index(drop=True)
        print(f"{kind}: {len(rows)} of {n_all} items are in one piece")
        w = (rows.gender == "WOMEN").mean()
        weights = {g: v for g, v in {"WOMEN": w, "MEN": 1 - w}.items() if v >= sc["min_gender_weight"]}
        total = sum(weights.values())
        weights = {g: v / total for g, v in weights.items()}
        rows = rows[rows.gender.isin(weights)].reset_index(drop=True)
        noun = NOUN[kind]
        run(kind, emb[rows.row.to_numpy()], rows.drop(columns=["row", "n_fragments"]), sc["k_candidates"],
            [f"a photo of {c} {noun}" for c in sc["colors"]],
            sc["shapes"][kind], [f"a photo of {s}" for s in sc["shapes"][kind]], weights)

    # ---- outfit styles (share of photos)
    emb, idx = load_emb(emb_dir, "outfit")
    pos = pd.Series(np.arange(len(idx)), index=idx.photo_id)
    rows = photos.copy()
    w = (rows.gender == "WOMEN").mean()
    run("outfit", emb[pos[rows.photo_id].to_numpy()], rows, sc["outfit_k_candidates"],
        [f"a photo of an outfit in {c}" for c in sc["outfit_colors"]],
        sc["outfit_styles"], [f"a photo of a {s} outfit" for s in sc["outfit_styles"]],
        {"WOMEN": w, "MEN": 1 - w})

    assign = pd.concat(assign, ignore_index=True)
    info = pd.concat(info, ignore_index=True)
    shares = pd.concat(shares, ignore_index=True).rename(columns={"label": "style"})
    trends = pd.concat(trends, ignore_index=True).rename(columns={"label": "style"})
    # hand-given names (from the example montages) and artefact flags; automatic names kept for reference
    info["auto_name"] = info["name"]
    info["name"] = info["style"].map(sc.get("names", {})).fillna(info["auto_name"])
    info["artifact"] = info["style"].isin(sc.get("artifacts", []))
    trends = trends.merge(info[["style", "name", "auto_name", "artifact"]], on="style")
    # multiple-testing correction across ALL reported styles (not per type); artefact clusters get none
    real = ~trends.artifact
    trends["q"] = np.nan
    trends.loc[real, "q"] = bh(trends.loc[real, "p"].to_numpy())
    pd.concat(stab_rows, ignore_index=True).to_parquet(out / "style_stability.parquet", index=False)
    np.savez(out / "style_centres.npz", **centres)
    assign.to_parquet(out / "style_assign.parquet", index=False)
    info.to_parquet(out / "style_info.parquet", index=False)
    shares.to_parquet(out / "style_shares.parquet", index=False)
    trends.to_parquet(out / "style_trends.parquet", index=False)
    pd.set_option("display.width", 220)
    t = trends[(trends.q < 0.05) & ~trends.artifact].sort_values("slope")
    print(f"\nsignificant style trends (q < 0.05, artefact clusters left out): {len(t)} of {(~trends.artifact).sum()}")
    print(t[["style", "name", "mean_share", "share_2017", "share_2019", "slope", "lo", "hi", "steps_agree", "q"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
