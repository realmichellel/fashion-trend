#!/usr/bin/env python
"""Label trends across the 12 collection rounds (see src/fashiontrend/trends.py for the method).

Labels are predicted for the unverified sample (1,667 photos per round) with the attention head
trained on VERIFIED photos only, so none of these photos was used to train the model that measures them.

  python scripts/run_trends.py            # -> outputs/trends/{label_probs,label_shares,label_trends}.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fashiontrend.data import multi_hot  # noqa: E402
from fashiontrend.heads import load_bags, load_trained, predict  # noqa: E402
from fashiontrend.trends import label_trends  # noqa: E402
from fashiontrend.utils import load_config, resolve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    tc = cfg["trends"]
    out_root = resolve(cfg["paths"]["outputs"])
    out = resolve(tc["out"])
    out.mkdir(parents=True, exist_ok=True)

    photos = pd.read_parquet(out_root / "photos.parquet")
    photos = photos[photos.verified_split.isna()].reset_index(drop=True)  # unverified sample only
    model, ck = load_trained(resolve(cfg["experiments"]["out"]) / "models" / tc["model_file"])
    X, P = load_bags(out_root / "embeddings", ck["model"], ck["input"], photos.photo_id, ck["slots"])
    probs = predict(model, X, P)
    classes = ck["classes"]
    exclude = set(cfg["experiments"]["eval_exclude"])
    keep = [k for k, c in enumerate(classes) if c not in exclude]
    classes = [classes[k] for k in keep]
    probs = probs[:, keep]
    print(f"{len(photos)} photos, {len(classes)} labels, model {tc['model_file']}")

    pd.concat([photos[["photo_id", "snapshot", "gender"]], pd.DataFrame(probs, columns=classes)], axis=1) \
        .to_parquet(out / "label_probs.parquet", index=False)

    women = (photos.gender == "WOMEN").mean()
    groups = {"all": {"WOMEN": women, "MEN": 1 - women}, "women": {"WOMEN": 1.0}, "men": {"MEN": 1.0}}
    shares, trends = label_trends(probs, classes, photos.snapshot.to_numpy(), photos.gender.to_numpy(),
                                  groups, n_boot=tc["n_boot"], seed=cfg["seed"])
    # independent check: the same trend measure on the uploaders' own tags (incomplete, no patterns,
    # but if they are incomplete at the same rate every year their trends should agree with the model's)
    tags = multi_hot(photos.labels_noisy, classes).astype(np.float32)
    tag_shares, tag_trends = label_trends(tags, classes, photos.snapshot.to_numpy(), photos.gender.to_numpy(),
                                          {"uploader_tags": groups["all"]}, n_boot=tc["n_boot"], seed=cfg["seed"])
    tagged = tags.any(0)
    tag_trends = tag_trends[tag_trends.label.isin(np.array(classes)[tagged])]
    shares = pd.concat([shares, tag_shares[tag_shares.label.isin(tag_trends.label)]], ignore_index=True)
    trends = pd.concat([trends, tag_trends], ignore_index=True)
    shares.to_parquet(out / "label_shares.parquet", index=False)
    trends.to_parquet(out / "label_trends.parquet", index=False)
    m = trends[trends.group == "all"].set_index("label").slope
    t = tag_trends.set_index("label").slope
    print(f"model vs uploader-tag trends: r = {np.corrcoef(m[t.index], t)[0, 1]:.3f} over {len(t)} labels")
    t = trends[trends.group == "all"].sort_values("slope")
    pd.set_option("display.width", 200)
    print(t[["label", "mean_share", "share_2017", "share_2019", "slope", "lo", "hi", "steps_agree", "q"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
