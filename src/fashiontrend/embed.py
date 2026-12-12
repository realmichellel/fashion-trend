"""Frozen visual embeddings: FashionCLIP (ViT-B/32, 512-d) and DINOv2 (ViT-S/14, 384-d).

Input: whole photos, garment box crops, or masked garments (see CropDataset), padded to square on white.
Output: L2-normalized float16 vectors, one row per item, saved as .npy with a parquet index.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

from .parse import garment_mask
from .utils import pad_to_square, realign_weights_


class Embedder:
    def __init__(self, name: str, cfg: dict, device: torch.device):
        self.name, self.device = name, device
        repo = cfg["embed"]["models"][name]
        if name == "fashionclip":
            self.processor = CLIPProcessor.from_pretrained(repo)
            self.model = realign_weights_(CLIPModel.from_pretrained(repo)).to(device).eval()
            self.dim = self.model.config.projection_dim
        elif name == "dinov2":
            self.processor = AutoImageProcessor.from_pretrained(repo)
            # Input is already square, so resize straight to 224 instead of resize-256 + center-crop.
            self.processor.size = {"height": 224, "width": 224}
            self.processor.do_center_crop = False
            self.model = realign_weights_(AutoModel.from_pretrained(repo)).to(device).eval()
            self.dim = self.model.config.hidden_size
        else:
            raise ValueError(f"unknown embedding model: {name}")

    @torch.no_grad()
    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        """Images must already be padded to square."""
        if self.name == "fashionclip":
            px = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
            feats = self.model.get_image_features(pixel_values=px)
            if not isinstance(feats, torch.Tensor):  # some transformers versions return an output object
                feats = feats.pooler_output
        else:
            px = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
            feats = self.model(pixel_values=px).pooler_output  # layer-normed CLS token
        return torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> np.ndarray:
        """FashionCLIP text embeddings (same space as images), used to name clusters."""
        assert self.name == "fashionclip", "only FashionCLIP has a text encoder"
        tok = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        feats = self.model.get_text_features(**tok)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        return torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy()


def crop_whole(img: Image.Image, pad_color) -> Image.Image:
    return pad_to_square(img, pad_color)


def crop_item(img: Image.Image, box, pad_color, labelmap: np.ndarray | None = None, class_ids=None,
              min_component_frac: float = 0.0) -> Image.Image:
    """Box crop (labelmap None) or masked crop (every non-item pixel set to the pad color), padded to square."""
    if labelmap is not None:
        mask, _ = garment_mask(labelmap, class_ids, min_component_frac)
        arr = np.asarray(img).copy()
        arr[~mask] = pad_color
        img = Image.fromarray(arr)
    x1, y1, x2, y2 = (int(v) for v in box)
    return pad_to_square(img.crop((x1, y1, x2, y2)), pad_color)


def crop_outfit(img: Image.Image, labelmap: np.ndarray, all_ids, pad_color) -> Image.Image:
    """All of the person's items together (union of every item mask), everything else set to the pad color."""
    m = np.isin(labelmap, all_ids)
    if not m.any():  # no item found (0.1% of photos): fall back to the whole photo
        return pad_to_square(img, pad_color)
    arr = np.asarray(img).copy()
    arr[~m] = pad_color
    ys, xs = np.nonzero(m)
    return pad_to_square(Image.fromarray(arr).crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)), pad_color)


class CropDataset(Dataset):
    """Images for one of the input modes (the whole photo vs. garment comparison):

    - "whole": the full photo
    - "box":   the item's bounding box (includes background and neighboring garments)
    - "mask":  the item's bounding box with every non-item pixel set to the pad color
    - "outfit": one image per photo: all of the person's items together (union of every item mask),
                everything else (background, skin, hair) set to the pad color; used for outfit styles
    Every image is padded to a square so preprocessing never cuts anything off.
    Items need columns path (+ x1, y1, x2, y2, parser_label, labelmap for box/mask; labelmap for outfit).
    """

    def __init__(self, items: pd.DataFrame, mode: str, cfg: dict):
        assert mode in ("whole", "box", "mask", "outfit"), mode
        self.mode = mode
        self.pad_color = tuple(cfg["embed"]["pad_color"])
        self.min_component_frac = cfg["parse"]["min_component_frac"]
        self.paths = items["path"].tolist()
        if mode == "outfit":
            self.labelmaps = items["labelmap"].tolist()
            self.all_ids = sorted({c for ids in cfg["parse"]["items"].values() for c in ids})
        if mode in ("box", "mask"):
            self.boxes = items[["x1", "y1", "x2", "y2"]].to_numpy().astype(int)
        if mode == "mask":
            self.labelmaps = items["labelmap"].tolist()
            self.class_ids = [cfg["parse"]["items"][x] for x in items["parser_label"]]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> Image.Image:
        img = Image.open(self.paths[i]).convert("RGB")
        if self.mode == "whole":
            return crop_whole(img, self.pad_color)
        if self.mode == "outfit":
            return crop_outfit(img, np.asarray(Image.open(self.labelmaps[i])), self.all_ids, self.pad_color)
        if self.mode == "mask":
            return crop_item(img, self.boxes[i], self.pad_color, np.asarray(Image.open(self.labelmaps[i])),
                             self.class_ids[i], self.min_component_frac)
        return crop_item(img, self.boxes[i], self.pad_color)


def _collate(batch):
    return batch


def embed_items(items: pd.DataFrame, embedder: Embedder, cfg: dict, mode: str) -> np.ndarray:
    ds = CropDataset(items, mode, cfg)
    dl = DataLoader(ds, batch_size=cfg["embed"]["batch_size"], num_workers=cfg["embed"]["num_workers"],
                    collate_fn=_collate, persistent_workers=False)
    out = np.zeros((len(ds), embedder.dim), dtype=np.float16)
    i = 0
    for batch in tqdm(dl, desc=f"embed[{embedder.name}]", unit="batch"):
        out[i : i + len(batch)] = embedder(batch)
        i += len(batch)
    return out


def save_embeddings(emb: np.ndarray, index: pd.DataFrame, out_path: str | Path) -> None:
    """Save vectors (.npy) plus the row index (.index.parquet) that says which item each row is."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path.with_suffix(".npy"), emb)
    index.reset_index(drop=True).to_parquet(out_path.with_suffix(".index.parquet"), index=False)
