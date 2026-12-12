"""Garment segmentation with a clothing-parsing model (frozen).

Model: SegFormer-B2 (Mix Transformer encoder + all-MLP decoder, 27.4M params) fine-tuned on
the ATR human-parsing dataset (checkpoint: mattmdjaga/segformer_b2_clothes). It labels every
pixel with one of 18 classes; we keep the items in cfg["parse"]["items"]: four clothing
classes plus shoes (left + right merged), bag and scarf.

Input: a photo.
Output: a per-pixel label map (saved as PNG) and one row per item: photo_id, parser_label
(the item name), box (x1, y1, x2, y2), area_frac, n_fragments. Crops and masks for the
embedding stage are re-derived from the saved label maps.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

from .utils import realign_weights_

ROW_COLS = ["parser_label", "x1", "y1", "x2", "y2", "area_frac", "n_fragments"]


class GarmentParser:
    def __init__(self, cfg: dict, device: torch.device):
        p = cfg["parse"]
        self.device = device
        self.processor = SegformerImageProcessor.from_pretrained(p["model"])
        self.model = realign_weights_(SegformerForSemanticSegmentation.from_pretrained(p["model"])).to(device).eval()

    @torch.no_grad()
    def __call__(self, images: list[Image.Image]) -> list[np.ndarray]:
        """One uint8 label map per image, at the image's original resolution."""
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits
        maps = []
        for lg, im in zip(logits, images):
            up = torch.nn.functional.interpolate(lg[None], size=im.size[::-1], mode="bilinear", align_corners=False)
            maps.append(up[0].argmax(0).to(torch.uint8).cpu().numpy())
        return maps


def garment_mask(labelmap: np.ndarray, class_ids, min_component_frac: float) -> tuple[np.ndarray, int]:
    """Pixels of one item (one or more parser classes), dropping fragments smaller than
    min_component_frac of the largest piece.

    Returns (mask, number of pieces kept). Used both when parsing and when cropping for embeddings,
    so the two always agree.
    """
    m = np.isin(labelmap, class_ids)
    comp, n = ndimage.label(m)
    if n == 0:
        return m, 0
    sizes = ndimage.sum(m, comp, range(1, n + 1))
    big = 1 + np.flatnonzero(sizes >= min_component_frac * sizes.max())
    return np.isin(comp, big), len(big)


def garments_from_labelmap(labelmap: np.ndarray, cfg: dict) -> list[dict]:
    p = cfg["parse"]
    H, W = labelmap.shape
    out = []
    for name, ids in p["items"].items():
        if np.isin(labelmap, ids).sum() < p["min_area_frac"] * H * W:
            continue
        mask, n_frag = garment_mask(labelmap, ids, p["min_component_frac"])
        ys, xs = np.nonzero(mask)
        out.append(dict(parser_label=name, x1=int(xs.min()), y1=int(ys.min()),
                        x2=int(xs.max()) + 1, y2=int(ys.max()) + 1,
                        area_frac=float(mask.sum() / (H * W)), n_fragments=n_frag))
    return out


def labelmap_path(out_dir: Path, photo_id: str) -> Path:
    return out_dir / "labelmaps" / f"{photo_id}.png"


def _write_shard(rows: list[dict], out_dir: Path) -> None:
    n = len(list(out_dir.glob("shard_*.parquet")))
    pd.DataFrame(rows, columns=["photo_id", *ROW_COLS]).to_parquet(out_dir / f"shard_{n:05d}.parquet", index=False)


def run_parsing(photos: pd.DataFrame, out_dir: str | Path, cfg: dict, device: torch.device) -> None:
    """Parse every photo; resumable (skips photos already saved in shards).

    Photos with no garment are stored as a row with empty fields, so they count as done.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    for f in out_dir.glob("shard_*.parquet"):
        done |= set(pd.read_parquet(f, columns=["photo_id"])["photo_id"])
    todo = photos[~photos["photo_id"].isin(done)]
    print(f"parse: {len(done)} photos already done, {len(todo)} to go")
    if todo.empty:
        return

    parser = GarmentParser(cfg, device)
    bs, shard_size = cfg["parse"]["batch_size"], cfg["parse"]["shard_size"]
    rows: list[dict] = []
    n_in_shard = 0
    for start in tqdm(range(0, len(todo), bs), desc="parse", unit="batch"):
        batch = todo.iloc[start : start + bs]
        images = [Image.open(p).convert("RGB") for p in batch["path"]]
        for pid, lab in zip(batch["photo_id"], parser(images)):
            lp = labelmap_path(out_dir, pid)
            lp.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(lab).save(lp)
            gs = garments_from_labelmap(lab, cfg)
            if gs:
                rows.extend({"photo_id": pid, **g} for g in gs)
            else:
                rows.append({"photo_id": pid})  # marks the photo as processed
        n_in_shard += len(batch)
        if n_in_shard >= shard_size:
            _write_shard(rows, out_dir)
            rows, n_in_shard = [], 0
    if rows:
        _write_shard(rows, out_dir)


def load_garments(out_dir: str | Path) -> pd.DataFrame:
    """All items (photos with none are dropped), with a stable garment_id and label-map path."""
    out_dir = Path(out_dir)
    shards = sorted(out_dir.glob("shard_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in shards], ignore_index=True)
    df = df.dropna(subset=["parser_label"]).reset_index(drop=True)
    df["garment_id"] = df.index
    df["labelmap"] = [str(labelmap_path(out_dir, pid)) for pid in df["photo_id"]]
    return df
