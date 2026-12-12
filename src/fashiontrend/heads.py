"""Models trained on top of FROZEN embeddings (FashionCLIP / DINOv2 never change).

A photo is a "bag" of item embeddings in fixed slots, one slot per parser item type
(upper-clothes, skirt, pants, dress, shoes, bag, scarf); the parser gives at most one item
per type, and a slot is empty when the item is absent. For the whole-photo input the bag
has a single slot.

- LinearProbe:   average the present items -> one linear layer -> 41 logits.
                 Measures how much the embedding itself already contains (research Q1, Q2).
- AttentionHead: per item a small MLP (+ a learned item-type embedding) -> per-class attention
                 over the items (each label learns which items to look at, e.g. Sneakers -> shoes)
                 -> per-class linear output. Attention-based multiple-instance pooling (research Q3).

Training uses binary cross-entropy per class with a loss mask: classes a photo has no label
information for (patterns, for photos that only have noisy labels) do not contribute.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn


# ---------------------------------------------------------------- data: photos -> bags of item embeddings

def load_bags(emb_dir: str | Path, model: str, inp: str, photo_ids, slots: list[str]):
    """Return (X, present): X (n_photos, n_slots, dim) float16, present (n_photos, n_slots) bool.

    inp: "whole" (1 slot), "box" / "mask" (one slot per item type), or "mask+whole" (items + whole photo).
    """
    emb_dir = Path(emb_dir)
    photo_ids = pd.Index(photo_ids)
    if inp == "mask+whole":
        Xm, Pm = load_bags(emb_dir, model, "mask", photo_ids, slots)
        Xw, Pw = load_bags(emb_dir, model, "whole", photo_ids, slots)
        return np.concatenate([Xm, Xw], 1), np.concatenate([Pm, Pw], 1)
    emb = np.load(emb_dir / f"{model}_{inp}.npy")
    index = pd.read_parquet(emb_dir / f"{model}_{inp}.index.parquet")
    rows = photo_ids.get_indexer(index["photo_id"])
    keep = rows >= 0
    if inp == "whole":
        X = np.zeros((len(photo_ids), 1, emb.shape[1]), np.float16)
        P = np.zeros((len(photo_ids), 1), bool)
        X[rows[keep], 0], P[rows[keep], 0] = emb[keep], True
        return X, P
    slot = pd.Index(slots).get_indexer(index["parser_label"])
    X = np.zeros((len(photo_ids), len(slots), emb.shape[1]), np.float16)
    P = np.zeros((len(photo_ids), len(slots)), bool)
    X[rows[keep], slot[keep]] = emb[keep]
    P[rows[keep], slot[keep]] = True
    return X, P


# ---------------------------------------------------------------- models

class LinearProbe(nn.Module):
    def __init__(self, dim: int, n_slots: int, n_classes: int, **_):
        super().__init__()
        self.fc = nn.Linear(dim, n_classes)
        self.scale = dim ** 0.5  # unit-norm embeddings -> per-dimension scale ~1 (faster optimization only)

    def forward(self, x, present):
        x = x * self.scale
        w = present.float().unsqueeze(-1)
        pooled = (x * w).sum(1) / w.sum(1).clamp(min=1)  # mean over present items (zeros if none)
        return self.fc(pooled), None


class AttentionHead(nn.Module):
    def __init__(self, dim: int, n_slots: int, n_classes: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU())
        self.slot_emb = nn.Parameter(torch.zeros(n_slots, hidden))  # "which item type is this"
        self.attn = nn.Linear(hidden, n_classes)                    # one attention score per (item, class)
        self.out_w = nn.Parameter(torch.randn(n_classes, hidden) / hidden ** 0.5)
        self.out_b = nn.Parameter(torch.zeros(n_classes))
        self.scale = dim ** 0.5

    def forward(self, x, present):
        h = self.mlp(x * self.scale) + self.slot_emb                               # (n, slots, hidden)
        a = self.attn(h).masked_fill(~present.unsqueeze(-1), float("-inf"))
        a = torch.softmax(a, dim=1).nan_to_num(0.0)                  # over items; photos with no item -> 0
        z = torch.einsum("nsc,nsh->nch", a, h)                       # per-class pooled feature
        return (z * self.out_w).sum(-1) + self.out_b, a


MODELS = {"probe": LinearProbe, "head": AttentionHead}


# ---------------------------------------------------------------- training

def mean_ap(y: np.ndarray, scores: np.ndarray, eval_mask: np.ndarray) -> float:
    aps = [average_precision_score(y[:, k], scores[:, k]) for k in np.flatnonzero(eval_mask) if y[:, k].any()]
    return float(np.mean(aps))


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, P: np.ndarray, bs: int = 1024, attention: bool = False):
    model.eval()
    dev = next(model.parameters()).device
    outs, atts = [], []
    for s in range(0, len(X), bs):
        logits, a = model(torch.from_numpy(X[s:s + bs]).to(dev).float(), torch.from_numpy(P[s:s + bs]).to(dev))
        outs.append(torch.sigmoid(logits).cpu().numpy())
        if attention and a is not None:
            atts.append(a.cpu().numpy())
    probs = np.concatenate(outs)
    return (probs, np.concatenate(atts) if atts else None) if attention else probs


@dataclass
class TrainResult:
    model: nn.Module
    best_step: int
    val_map: float
    history: list = field(default_factory=list)


def train(kind: str, Xtr, Ptr, Ytr, Mtr, Xva, Pva, Yva, eval_mask, *, lr=1e-3, weight_decay=1e-4,
          steps=4000, eval_every=100, batch_size=256, patience=10, seed=0, device="cpu", **model_kw) -> TrainResult:
    """AdamW + masked BCE, a fixed budget of update steps (so small and large training sets get the
    same number of updates), cosine learning rate. Every eval_every steps the validation mAP is
    computed; the best checkpoint is kept, and training stops after `patience` evals without gain."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MODELS[kind](Xtr.shape[2], Xtr.shape[1], Ytr.shape[1], **model_kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Ytr_t, Mtr_t = torch.from_numpy(Ytr).float().to(device), torch.from_numpy(Mtr).float().to(device)
    Xtr_t, Ptr_t = torch.from_numpy(Xtr).to(device), torch.from_numpy(Ptr).to(device)  # float16 copy on device
    best = TrainResult(model, -1, -1.0)
    best_state, since_best, perm, pos, running = None, 0, rng.permutation(len(Xtr)), 0, []
    for step in range(1, steps + 1):
        if pos + batch_size > len(perm):
            perm, pos = rng.permutation(len(Xtr)), 0
        i = torch.from_numpy(np.sort(perm[pos:pos + batch_size])).to(device)
        pos += batch_size
        model.train()
        logits, _ = model(Xtr_t[i].float(), Ptr_t[i])
        loss = nn.functional.binary_cross_entropy_with_logits(logits, Ytr_t[i], reduction="none")
        loss = (loss * Mtr_t[i]).sum() / Mtr_t[i].sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        running.append(loss.item())
        if step % eval_every == 0 or step == steps:
            val = mean_ap(Yva, predict(model, Xva, Pva), eval_mask)
            best.history.append({"step": step, "train_loss": float(np.mean(running)), "val_mAP": val})
            running = []
            if val > best.val_map:
                best.val_map, best.best_step, since_best = val, step, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                since_best += 1
                if since_best >= patience:
                    break
    model.load_state_dict(best_state)
    best.model = model.cpu()
    return best


def load_trained(path: str | Path) -> tuple[nn.Module, dict]:
    """Rebuild a model saved by scripts/run_experiments.py; returns (model in eval mode, saved info)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    kw = {k: v for k, v in ck["params"].items() if k in ("hidden", "dropout")}
    model = MODELS[ck["kind"]](ck["dim"], ck["n_slots"], ck["n_classes"], **kw)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck
