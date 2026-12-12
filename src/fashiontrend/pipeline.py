"""End-to-end analysis of ONE new photo, with exactly the same steps as the batch pipeline:

photo -> clothing parser (label map + items) -> masked item crops, whole photo, outfit crop
      -> FashionCLIP embeddings -> attention head (41 labels + which item each label looked at)
      -> nearest discovered style per item and for the outfit (+ that style's 2017-2019 trend).

Used by the Gradio demo (app.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .embed import Embedder, crop_item, crop_outfit, crop_whole
from .evaluate import class_groups
from .heads import load_trained, predict
from .parse import GarmentParser, garments_from_labelmap
from .styles import normalize
from .utils import get_device, load_config, resolve
from .viz import overlay_labelmap


class Pipeline:
    def __init__(self, config: str | None = None, head_file: str | None = None):
        cfg = self.cfg = load_config(config)
        self.device = get_device(cfg["device"])
        exp = resolve(cfg["experiments"]["out"])
        w = cfg["experiments"].get("neg_weight")
        head_file = head_file or f"head__fashionclip__mask+whole__noisy=all{'' if w is None else f'__neg={w}'}.pt"
        self.head, ck = load_trained(exp / "models" / head_file)
        assert ck["model"] == "fashionclip" and ck["input"] == "mask+whole", "the demo expects a FashionCLIP mask+whole head"
        self.classes, self.slots = ck["classes"], ck["slots"]
        self.groups = class_groups(self.classes)
        self.exclude = set(cfg["experiments"]["eval_exclude"])
        self.parser = GarmentParser(cfg, self.device)
        self.clip = Embedder("fashionclip", cfg, self.device)
        self.pad = tuple(cfg["embed"]["pad_color"])
        self.items = cfg["parse"]["items"]
        self.all_ids = sorted({c for ids in self.items.values() for c in ids})

        tr = resolve(cfg["trends"]["out"])
        lt = pd.read_parquet(tr / "label_trends.parquet")
        self.label_trends = lt[lt.group == "all"].set_index("label")
        sty = resolve(cfg["styles"]["out"])
        z = np.load(sty / "style_centres.npz")
        self.centres = {k: z[k] for k in z.files}
        self.style_info = pd.read_parquet(sty / "style_info.parquet").set_index("style")
        self.style_trends = pd.read_parquet(sty / "style_trends.parquet").set_index("style")
        self.max_fragments = cfg["styles"]["max_fragments"]

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _trend_text(row) -> str:
        if row is None or pd.isna(row.q):
            return ""
        arrow = "↑" if row.slope > 0 else "↓"
        sig = "" if row.q < 0.05 else ", not significant"
        return f"{arrow} {row.slope:+.1f} pp/yr ({row.share_2017:.0f}% → {row.share_2019:.0f}%{sig})"

    def _nearest_style(self, kind: str, emb: np.ndarray):
        if kind not in self.centres:
            return None, None
        sims = self.centres[kind] @ normalize(emb[None])[0]
        sid = f"{kind}:{int(np.argmax(sims))}"
        info = self.style_info.loc[sid]
        if info.artifact:
            return None, info
        return sid, info

    # ------------------------------------------------------------ main
    @torch.no_grad()
    def analyze(self, img: Image.Image) -> dict:
        img = img.convert("RGB")
        lab = self.parser([img])[0]
        found = garments_from_labelmap(lab, self.cfg)

        crops = [crop_item(img, (g["x1"], g["y1"], g["x2"], g["y2"]), self.pad, lab, self.items[g["parser_label"]],
                         self.cfg["parse"]["min_component_frac"]) for g in found]
        emb = self.clip(crops + [crop_whole(img, self.pad), crop_outfit(img, lab, self.all_ids, self.pad)])
        item_emb, whole_emb, outfit_emb = emb[: len(found)], emb[-2], emb[-1]

        # bag of items in the same slot order as training: 7 item slots + the whole photo
        X = np.zeros((1, len(self.slots) + 1, emb.shape[1]), np.float32)
        P = np.zeros((1, len(self.slots) + 1), bool)
        for g, e in zip(found, item_emb):
            k = self.slots.index(g["parser_label"])
            X[0, k], P[0, k] = e, True
        X[0, -1], P[0, -1] = whole_emb, True
        probs, att = predict(self.head, X.astype(np.float16), P, attention=True)
        probs, att = probs[0], att[0]  # (41,), (slots + 1, 41)
        slot_names = self.slots + ["whole photo"]

        rows = []
        for k, c in enumerate(self.classes):
            if c in self.exclude:
                continue
            a = np.where(P[0], att[:, k], -1)
            j = int(np.argmax(a))
            rows.append({"Label": c.replace("_", "/"), "Group": self.groups[c], "Probability": round(float(probs[k]), 3),
                         "Looked at": f"{slot_names[j]} ({a[j]:.0%})",
                         "Trend 2017→2019": self._trend_text(self.label_trends.loc[c]) if c in self.label_trends.index else ""})
        labels = pd.DataFrame(rows).sort_values("Probability", ascending=False).reset_index(drop=True)

        items = []
        for g, crop, e in zip(found, crops, item_emb):
            caption = g["parser_label"]
            if g["parser_label"] in self.centres:
                if g["n_fragments"] > self.max_fragments:
                    caption += "\nstyle: — (item in several pieces)"
                else:
                    sid, info = self._nearest_style(g["parser_label"], e)
                    if sid is None:
                        caption += "\nstyle: — (unclear, partly hidden)"
                    else:
                        caption += f"\n{info['name']}\n{self._trend_text(self.style_trends.loc[sid])}"
            else:
                caption += "\n(no style groups for this item type)"
            items.append((crop, caption))

        sid, info = self._nearest_style("outfit", outfit_emb)
        outfit = ("Outfit style: unclear (partly hidden items)" if sid is None else
                  f"**Outfit style:** {info['name']} — {self._trend_text(self.style_trends.loc[sid])}")
        return {"overlay": overlay_labelmap(img, lab, self.items), "items": items, "labels": labels, "outfit": outfit,
                "outfit_crop": crop_outfit(img, lab, self.all_ids, self.pad)}
