"""Shared helpers: config, paths, device, seeding, image padding."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the repository root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def get_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def realign_weights_(model: torch.nn.Module) -> torch.nn.Module:
    """Copy every parameter and buffer into freshly allocated (aligned) memory, in place.

    Workaround for a silent CPU bug: transformers memory-maps safetensors checkpoints, and
    FashionCLIP's tensors land at addresses that are not 4-byte aligned. With PyTorch 2.15 on
    macOS 14, Apple Accelerate's matrix multiply returns garbage (huge values -> NaN) for such
    weights. Cloning moves them to aligned memory and gives correct results.
    """
    for p in model.parameters():
        p.data = p.data.clone()
    for mod in model.modules():
        for name, buf in list(mod._buffers.items()):
            if buf is not None:
                mod._buffers[name] = buf.clone()
    return model


def pad_to_square(img: Image.Image, fill=(255, 255, 255)) -> Image.Image:
    """Pad to a square canvas so resize+center-crop preprocessing never cuts off part of a garment."""
    w, h = img.size
    if w == h:
        return img
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), tuple(fill))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas
