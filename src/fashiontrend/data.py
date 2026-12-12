"""RichWear metadata and labels, photo listing, snapshot-balanced sampling and chronological splits."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# RichWear file names start with the upload time, e.g. 20170804215838453_500.jpg
_TS = re.compile(r"^(\d{14})")


def photo_timestamp(name: str) -> pd.Timestamp:
    m = _TS.match(Path(name).name)
    return pd.to_datetime(m.group(1), format="%Y%m%d%H%M%S") if m else pd.NaT


def list_photos(photo_dir: str | Path) -> pd.DataFrame:
    """One row per photo: photo_id (folder/stem), path, folder, timestamp, month."""
    paths = sorted(Path(photo_dir).rglob("*.jpg"))
    df = pd.DataFrame({"path": [str(p) for p in paths]})
    df["folder"] = [p.parent.name for p in paths]
    df["photo_id"] = [f"{p.parent.name}/{p.stem}" for p in paths]
    df["timestamp"] = [photo_timestamp(p.name) for p in paths]
    df["month"] = df["timestamp"].dt.to_period("M").astype(str)
    return df


def sample_per_snapshot(df: pd.DataFrame, n_per_snapshot: int, seed: int = 0) -> pd.DataFrame:
    """Take n photos from every snapshot. Nested: every photo gets one fixed random rank (from
    the seed) and the lowest ranks are taken, so a larger n gives a superset of a smaller n."""
    rank = pd.Series(np.random.default_rng(seed).permutation(len(df)), index=df.index)
    keep = rank.groupby(df["snapshot"]).rank() <= n_per_snapshot
    return df[keep]


# ---------------------------------------------------------------- RichWear metadata

def _read_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def load_classes(root: str | Path) -> list[str]:
    """The 41 RichWear classes in file order: 5 patterns, 12 colors, 24 categories."""
    return [c for c in _read_lines(Path(root) / "classes.txt") if c]


def load_richwear(root: str | Path, n_train=3043, n_val=325, n_test=500) -> pd.DataFrame:
    """One row per photo: photo_id, path, date (upload date from date.txt), month, gender,
    labels_noisy, labels_verified (None outside the verified subset), verified_split.

    Per the dataset README, the first 3,868 photos in photos.txt are the manually verified
    subset, in order: 3,043 train, 325 validation, 500 test.
    """
    root = Path(root)
    files = _read_lines(root / "photos.txt")
    df = pd.DataFrame({"file": files})
    df["photo_id"] = df["file"].str.replace(r"\.jpg$", "", regex=True)
    df["path"] = [str(root / "photos" / f) for f in files]
    df["date"] = pd.to_datetime(_read_lines(root / "date.txt"), format="%Y/%m/%d", errors="coerce")
    df["timestamp"] = df["date"]  # used by sampling / chronological splitting
    df["month"] = df["date"].dt.to_period("M").astype(str)
    # RichWear was crawled in 12 two-week snapshots; the folder prefix ("5-3") is the snapshot number.
    df["snapshot"] = df["file"].str.split("-", n=1).str[0].astype(int)
    df["gender"] = _read_lines(root / "gender.txt")
    df["labels_noisy"] = _read_lines(root / "label_noisy.txt")
    verified = _read_lines(root / "label_verified.txt")
    nv = len(verified)
    assert nv == n_train + n_val + n_test, nv
    df["labels_verified"] = verified + [None] * (len(df) - nv)
    df["verified_split"] = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test + [None] * (len(df) - nv)
    return df


def multi_hot(labels: pd.Series, classes: list[str]) -> np.ndarray:
    """Comma-separated label strings -> (n, n_classes) 0/1 matrix ('nan' / empty = no labels)."""
    idx = {c: i for i, c in enumerate(classes)}
    out = np.zeros((len(labels), len(classes)), dtype=np.int8)
    for r, s in enumerate(labels):
        if not isinstance(s, str) or s in ("", "nan"):
            continue
        for x in s.split(","):
            x = x.strip()
            if x in idx:
                out[r, idx[x]] = 1
    return out
