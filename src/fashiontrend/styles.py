"""Style discovery: k-means on FashionCLIP embeddings, named with FashionCLIP text prompts.

Two levels:
- item styles:   per item type (e.g. all pants), on the masked-garment embeddings. A style's share is
                 measured WITHIN its type ("% of pants that are wide-leg"), so it is separate from the
                 type's own popularity (pants vs. skirts), which the label trends already cover.
- outfit styles: on the "outfit" embedding (all of a person's items together, background removed).
                 A style's share is the share of photos.

Naming: FashionCLIP puts images and text in one space. For each cluster, its centre (mean embedding)
is compared with text prompts ("a photo of wide-leg pants", "a photo of beige pants", ...); the
prompt that matches this cluster MORE than the other clusters of the same type wins (similarity
minus the mean similarity over the clusters), so every cluster gets its most distinctive words.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

NOUN = {"upper-clothes": "top", "pants": "pants", "skirt": "skirt", "dress": "dress", "shoes": "shoes", "bag": "bag"}


def normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)


def cluster(X: np.ndarray, k: int, seed: int = 0, n_init: int = 4):
    """k-means on unit-length embeddings (so Euclidean distance ~ cosine distance).
    Returns (labels, centres (unit length), similarity of each row to its centre)."""
    X = normalize(X)
    km = KMeans(k, n_init=n_init, random_state=seed).fit(X)
    C = normalize(km.cluster_centers_)
    return km.labels_, C, (X * C[km.labels_]).sum(1)


def choose_k(X: np.ndarray, candidates, threshold: float = 0.9, seeds=(0, 1, 2), n_init: int = 4):
    """Largest k whose k-means partition is reproducible: mean adjusted Rand index between runs
    from different random starts >= threshold. Returns (k, {k: ARI})."""
    X = normalize(X)
    scores = {}
    for k in candidates:
        L = [KMeans(k, n_init=n_init, random_state=s).fit_predict(X) for s in seeds]
        scores[k] = float(np.mean([adjusted_rand_score(L[i], L[j]) for i in range(len(L)) for j in range(i + 1, len(L))]))
    ok = [k for k in candidates if scores[k] >= threshold]
    return (max(ok) if ok else min(candidates)), scores


def reorder_by_size(labels: np.ndarray, C: np.ndarray):
    """Renumber clusters 0..k-1 from largest to smallest (stable ids for tables and figures)."""
    order = np.argsort(-np.bincount(labels, minlength=len(C)))
    new = np.empty_like(order)
    new[order] = np.arange(len(order))
    return new[labels], C[order]


def distinctive_words(C: np.ndarray, T: np.ndarray, words: list[str], top: int = 3):
    """For each centre: the `top` words whose prompts match it most relative to the other centres."""
    S = C @ T.T                      # (k, n_words) cosine similarity
    rel = S - S.mean(0, keepdims=True)
    idx = np.argsort(-rel, axis=1)[:, :top]
    return [[(words[j], float(rel[i, j])) for j in row] for i, row in enumerate(idx)]
