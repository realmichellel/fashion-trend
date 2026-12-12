"""FashionCLIP zero-shot predictions in RichWear's own classes (no training on RichWear).

"Zero-shot": each image embedding is compared with text embeddings of prompts written from
the class names ("a photo of a skirt", "a photo of black pants", ...); the most similar
prompts win. FashionCLIP never sees a RichWear label.

Per parsed item it predicts
- category: softmax over the RichWear categories allowed for the item's parser class
  (shoes -> Shoes/Sandals/Boots/Pumps/Sneakers, ...), because the parser's coarse class is reliable
- color:    softmax over the 12 RichWear colors   ("a photo of black pants")
- pattern:  softmax over the 5 RichWear patterns  ("a photo of plaid skirt")
For the whole-photo baseline (no parsing) the same classes are scored with
"a photo of a person wearing ..." prompts, unconstrained.

No items are filtered here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .embed import Embedder

LOGIT_SCALE = 100.0  # CLIP's usual logit scale


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


class ZeroShot:
    def __init__(self, embedder: Embedder, cfg: dict):
        z = cfg["zeroshot"]
        self.z = z
        self.categories = list(z["categories"])
        self.colors = list(z["colors"])
        self.patterns = list(z["patterns"])
        self.items = list(cfg["parse"]["items"])
        enc = embedder.encode_text
        self.cat_text = enc([z["category_template"].format(z["categories"][c]) for c in self.categories])
        attr = z["attribute_template"]
        self.color_text = {it: enc([attr.format(attr=z["colors"][c], noun=z["noun"][it]) for c in self.colors])
                           for it in self.items}
        self.pattern_text = {it: enc([attr.format(attr=z["patterns"][p], noun=z["noun"][it]) for p in self.patterns])
                             for it in self.items}
        w = z["whole_photo_template"]
        self.whole_cat_text = enc([w.format(z["categories"][c]) for c in self.categories])
        self.whole_color_text = enc([w.format(f'{z["colors"][c]} clothes') for c in self.colors])
        self.whole_pattern_text = enc([w.format(f'{z["patterns"][p]} clothes') for p in self.patterns])

    @property
    def classes(self) -> list[str]:
        return self.patterns + self.colors + self.categories

    def predict_items(self, emb: np.ndarray, parser_labels) -> pd.DataFrame:
        """One row per item: a probability column per class, plus garment_type / color / pattern (argmax)."""
        emb = emb.astype(np.float32)
        labels = np.asarray(parser_labels)
        cat = LOGIT_SCALE * emb @ self.cat_text.T
        for it in self.items:
            rows = labels == it
            cat[np.ix_(rows, ~np.isin(self.categories, self.z["allowed"][it]))] = -np.inf
        col = np.zeros((len(emb), len(self.colors)), np.float32)
        pat = np.zeros((len(emb), len(self.patterns)), np.float32)
        for it in self.items:
            rows = labels == it
            if rows.any():
                col[rows] = LOGIT_SCALE * emb[rows] @ self.color_text[it].T
                pat[rows] = LOGIT_SCALE * emb[rows] @ self.pattern_text[it].T
        return self._frame(_softmax(cat), _softmax(col), _softmax(pat))

    def predict_whole(self, emb: np.ndarray) -> pd.DataFrame:
        """Whole-photo baseline: one row per photo, unconstrained."""
        emb = emb.astype(np.float32)
        return self._frame(_softmax(LOGIT_SCALE * emb @ self.whole_cat_text.T),
                           _softmax(LOGIT_SCALE * emb @ self.whole_color_text.T),
                           _softmax(LOGIT_SCALE * emb @ self.whole_pattern_text.T))

    def _frame(self, cat, col, pat) -> pd.DataFrame:
        df = pd.DataFrame(np.concatenate([pat, col, cat], axis=1), columns=self.classes)
        df["garment_type"] = np.array(self.categories)[cat.argmax(1)]
        df["color"] = np.array(self.colors)[col.argmax(1)]
        df["pattern"] = np.array(self.patterns)[pat.argmax(1)]
        return df


def photo_level(item_preds: pd.DataFrame, photo_ids, all_photo_ids, classes: list[str]):
    """RichWear labels describe whole photos, so per-item predictions are combined per photo.

    Returns (scores, top_choice): scores = max probability over the photo's items per class;
    top_choice = 1 if any item's argmax category / color / pattern is that class.
    Photos with no parsed item get zeros.
    """
    df = item_preds.copy()
    df["photo_id"] = list(photo_ids)
    scores = df.groupby("photo_id")[classes].max().reindex(all_photo_ids, fill_value=0.0)
    top = pd.DataFrame(0, index=scores.index, columns=classes, dtype=np.int8)
    for col in ["garment_type", "color", "pattern"]:
        for pid, cls in zip(df["photo_id"], df[col]):
            top.loc[pid, cls] = 1
    return scores, top
