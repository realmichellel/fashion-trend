"""Figure helpers: parser overlays and image grids."""
from __future__ import annotations

from PIL import Image, ImageDraw

ITEM_COLORS = {"upper-clothes": (230, 57, 70), "skirt": (42, 157, 143), "pants": (58, 134, 255),
               "dress": (233, 196, 106), "shoes": (131, 56, 236), "bag": (251, 133, 0), "scarf": (255, 0, 110)}


def overlay_labelmap(img: Image.Image, labelmap, items: dict, alpha: float = 0.5) -> Image.Image:
    """Tint each parsed item's pixels (items: name -> parser class ids, from cfg["parse"]["items"])."""
    import numpy as np

    arr = np.asarray(img.convert("RGB")).astype(float)
    for name, ids in items.items():
        col = ITEM_COLORS.get(name, (0, 0, 0))
        m = np.isin(labelmap, ids)
        arr[m] = (1 - alpha) * arr[m] + alpha * np.array(col)
    return Image.fromarray(arr.astype(np.uint8))


def image_grid(images: list[Image.Image], ncols: int, cell: tuple[int, int], captions: list[str] | None = None) -> Image.Image:
    W, H = cell
    cap_h = 14 if captions else 0
    nrows = (len(images) + ncols - 1) // ncols
    sheet = Image.new("RGB", (W * ncols, (H + cap_h) * nrows), "white")
    d = ImageDraw.Draw(sheet)
    for i, im in enumerate(images):
        x, y = (i % ncols) * W, (i // ncols) * (H + cap_h)
        im = im.convert("RGB").copy()
        im.thumbnail((W, H))
        sheet.paste(im, (x + (W - im.width) // 2, y + (H - im.height) // 2))
        if captions:
            d.text((x + 3, y + H), captions[i][: W // 6], fill=(0, 0, 0))
    return sheet
