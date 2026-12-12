#!/usr/bin/env python
"""Run one pipeline stage from the command line.

Examples:
  python scripts/run_stage.py sample                                    # -> outputs/photos.parquet
  python scripts/run_stage.py parse --photos outputs/photos.parquet
  python scripts/run_stage.py embed --model fashionclip --input mask    # also zero-shot category/color/pattern
  python scripts/run_stage.py embed --model dinov2 --input whole
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # let rare unsupported ops fall back to CPU
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from fashiontrend.data import list_photos  # noqa: E402
from fashiontrend.utils import get_device, load_config, resolve, set_seed  # noqa: E402


def load_photos(arg: str) -> pd.DataFrame:
    """A photos parquet (from the data stage) or a folder of .jpg files."""
    return pd.read_parquet(resolve(arg)) if arg.endswith(".parquet") else list_photos(resolve(arg))


def cmd_sample(args, cfg, device):
    """All verified photos + n per snapshot from the rest (balanced over the 12 snapshots)."""
    from fashiontrend.data import load_richwear, sample_per_snapshot

    meta = load_richwear(resolve(cfg["paths"]["richwear_root"]))
    verified = meta[meta.verified_split.notna()]
    rest = sample_per_snapshot(meta[meta.verified_split.isna()], cfg["sample"]["n_per_snapshot"], cfg["seed"])
    photos = pd.concat([verified, rest]).drop(columns=["file"]).reset_index(drop=True)
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    photos.to_parquet(out, index=False)
    print(f"{len(photos)} photos ({len(verified)} verified + {len(rest)} sampled) -> {out}")
    print(pd.crosstab(photos.snapshot, photos.verified_split.fillna("unverified")).to_string())


def cmd_parse(args, cfg, device):
    from fashiontrend.parse import run_parsing

    photos = load_photos(args.photos)
    if args.limit:
        photos = photos.head(args.limit)
    run_parsing(photos, resolve(args.out), cfg, device)


def cmd_embed(args, cfg, device):
    from fashiontrend.embed import Embedder, embed_items, save_embeddings
    from fashiontrend.parse import load_garments

    photos = load_photos(args.photos)
    if args.input == "whole":
        items = photos
    elif args.input == "outfit":
        from fashiontrend.parse import labelmap_path
        items = photos.assign(labelmap=[str(labelmap_path(resolve(args.garments), pid)) for pid in photos.photo_id])
    else:
        items = load_garments(resolve(args.garments)).merge(photos[["photo_id", "path"]], on="photo_id")
    if args.limit:
        items = items.head(args.limit)
    embedder = Embedder(args.model, cfg, device)
    emb = embed_items(items, embedder, cfg, args.input)
    out = resolve(args.out) / f"{args.model}_{args.input}"
    save_embeddings(emb, items.drop(columns=["path", "labelmap"], errors="ignore"), out)
    print(f"saved {emb.shape} -> {out}.npy")

    if args.model == "fashionclip" and args.input == "mask":
        # Zero-shot RichWear category / color / pattern for every item (on the cleanest crop;
        # categories restricted to those consistent with the parser's class).
        from fashiontrend.zeroshot import ZeroShot

        preds = ZeroShot(embedder, cfg).predict_items(emb, items["parser_label"])
        preds = pd.concat([items[["garment_id", "photo_id", "parser_label"]].reset_index(drop=True), preds], axis=1)
        preds.to_parquet(resolve(args.out) / "zeroshot_items.parquet", index=False)
        print(preds["garment_type"].value_counts().to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    sub = p.add_subparsers(dest="stage", required=True)

    a = sub.add_parser("sample", help="choose the photos to process -> photos.parquet")
    a.add_argument("--out", default="outputs/photos.parquet")

    s = sub.add_parser("parse", help="clothing parser: garment masks + boxes (resumable)")
    s.add_argument("--photos", default="outputs/photos.parquet")
    s.add_argument("--out", default="outputs/parsing")
    s.add_argument("--limit", type=int, default=None)

    e = sub.add_parser("embed", help="FashionCLIP / DINOv2 embeddings")
    e.add_argument("--model", choices=["fashionclip", "dinov2"], required=True)
    e.add_argument("--input", choices=["whole", "box", "mask", "outfit"], required=True)
    e.add_argument("--photos", default="outputs/photos.parquet")
    e.add_argument("--garments", default="outputs/parsing")
    e.add_argument("--out", default="outputs/embeddings")
    e.add_argument("--limit", type=int, default=None)

    args = p.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    print(f"device: {device}")
    {"sample": cmd_sample, "parse": cmd_parse, "embed": cmd_embed}[args.stage](args, cfg, device)


if __name__ == "__main__":
    main()
