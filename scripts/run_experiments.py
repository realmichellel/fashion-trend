#!/usr/bin/env python
"""Zero-shot vs. linear probe vs. trained head, for every embedding model and input.

Needs outputs/photos.parquet and outputs/embeddings/{model}_{input}.npy (run_stage.py sample/parse/embed).

Data roles (no leakage):
  train = 3,043 verified-train photos (verified labels, all classes)
        + sampled unverified photos (noisy uploader tags; patterns masked out of the loss, noisy labels have none;
          a class the uploader did not tag is a weak negative, loss weight experiments.neg_weight)
  val   = 325 verified-val photos  -> hyperparameters, early stopping, prompt choices
  test  = 500 verified-test photos -> reported numbers only

Each result row = one trained model (or zero-shot setting) with its per-class test AP; rows are
cached in <out>/runs.parquet, so re-running only computes what is missing.

  python scripts/run_experiments.py            # everything
  python scripts/run_experiments.py --only zeroshot probe
  python scripts/run_experiments.py --only negw   # missing noisy tag = unknown / weak negative
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from fashiontrend.data import load_classes, multi_hot  # noqa: E402
from fashiontrend.evaluate import class_groups  # noqa: E402
from fashiontrend.heads import load_bags, mean_ap, predict, train  # noqa: E402
from fashiontrend.utils import get_device, load_config, resolve  # noqa: E402

MODELS = ["fashionclip", "dinov2"]
INPUTS = ["whole", "box", "mask"]


class Data:
    """Labels, loss masks and photo roles, shared by every experiment."""

    def __init__(self, cfg):
        root = resolve(cfg["paths"]["richwear_root"])
        self.classes = load_classes(root)
        self.groups = class_groups(self.classes)
        self.photos = pd.read_parquet(resolve(cfg["paths"]["outputs"]) / "photos.parquet")
        p = self.photos
        self.role = np.where(p.verified_split.isna(), "noisy", p.verified_split.fillna("").to_numpy())
        y_noisy = multi_hot(p.labels_noisy, self.classes)
        y_ver = multi_hot(p.labels_verified, self.classes)
        verified = p.verified_split.notna().to_numpy()
        self.Y = np.where(verified[:, None], y_ver, y_noisy).astype(np.float32)
        is_pattern = np.array([self.groups[c] == "pattern" for c in self.classes])
        self.M = np.ones_like(self.Y)
        self.M[np.ix_(~verified, is_pattern)] = 0  # noisy labels carry no pattern information
        self.noisy = ~verified
        self.eval_mask = ~np.isin(self.classes, cfg["experiments"]["eval_exclude"])
        # nested random order of the noisy photos, for the "how many noisy photos" curve
        noisy = np.flatnonzero(self.role == "noisy")
        self.noisy_order = noisy[np.random.default_rng(cfg["seed"]).permutation(len(noisy))]

    def idx(self, role):
        return np.flatnonzero(self.role == role)

    def loss_mask(self, neg_weight=None):
        """Loss weights. neg_weight=None: a missing noisy tag is a full negative (weight 1).
        Otherwise a class a noisy photo is NOT tagged with gets weight neg_weight (0 = unknown);
        its tags (positives) keep weight 1. Verified photos are unchanged."""
        if neg_weight is None:
            return self.M
        M = self.M.copy()
        rows = self.noisy[:, None] & (self.Y == 0)
        M[rows] *= neg_weight
        return M

    def train_idx(self, n_noisy=None):
        noisy = self.noisy_order if n_noisy is None else self.noisy_order[:n_noisy]
        return np.sort(np.concatenate([self.idx("train"), noisy]))


def per_class_ap(y, scores, classes, eval_mask):
    return {f"AP:{c}": (float(average_precision_score(y[:, k], scores[:, k])) if eval_mask[k] and y[:, k].any()
                        else np.nan) for k, c in enumerate(classes)}


def summarize(row, data):
    aps = {c: row[f"AP:{c}"] for c in data.classes}
    for g in ["category", "color", "pattern"]:
        row[f"test_mAP_{g}"] = float(np.nanmean([v for c, v in aps.items() if data.groups[c] == g]))
    row["test_mAP_all"] = float(np.nanmean(list(aps.values())))
    return row


class Runner:
    def __init__(self, cfg, out):
        self.cfg, self.ex = cfg, cfg["experiments"]
        self.out = out
        (out / "preds").mkdir(parents=True, exist_ok=True)
        (out / "models").mkdir(parents=True, exist_ok=True)
        self.runs_path = out / "runs.parquet"
        self.runs = pd.read_parquet(self.runs_path) if self.runs_path.exists() else pd.DataFrame()
        self.data = Data(cfg)
        self.emb_dir = resolve(cfg["paths"]["outputs"]) / "embeddings"
        self.slots = list(cfg["parse"]["items"])
        self._bags = {}
        self.device = get_device(cfg["device"])

    def done(self, name):
        return bool(len(self.runs)) and bool((self.runs["name"] == name).any())

    def save(self, row, scores=None):
        old = self.runs[self.runs["name"] != row["name"]] if len(self.runs) else self.runs
        self.runs = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
        self.runs.to_parquet(self.runs_path, index=False)
        if scores is not None:
            np.save(self.out / "preds" / f"{row['name'].replace('|', '__')}.npy", scores.astype(np.float32))
        print(f"  {row['name']:60s} val {row.get('val_mAP', np.nan):.3f}  test {row['test_mAP_all']:.3f}"
              f"  (cat {row['test_mAP_category']:.3f} col {row['test_mAP_color']:.3f} pat {row['test_mAP_pattern']:.3f})",
              flush=True)

    def bags(self, model, inp):
        if (model, inp) not in self._bags:
            self._bags[(model, inp)] = load_bags(self.emb_dir, model, inp, self.data.photos.photo_id, self.slots)
        return self._bags[(model, inp)]

    # ------------------------------------------------------------ zero-shot (FashionCLIP text prompts)
    def zeroshot(self):
        """Tuned (prompts + one-piece fusion chosen on val) and untuned (original prompts, items only)."""
        import copy

        from fashiontrend.embed import Embedder
        from fashiontrend.zeroshot import ZeroShot

        d = self.data
        variants = {"none": (self.cfg, self.cfg["zeroshot"].get("fuse_whole", []))}
        untuned = copy.deepcopy(self.cfg)
        untuned["zeroshot"]["categories"].update(self.cfg["zeroshot"].get("untuned_categories", {}))
        variants["untuned"] = (untuned, [])
        todo = [(v, i) for v in variants for i in INPUTS if not self.done(self._zs_name(v, i))]
        if not todo:
            return
        embedder = Embedder("fashionclip", self.cfg, torch.device("cpu"))
        zss = {v: ZeroShot(embedder, c) for v, (c, _) in variants.items()}
        X, _ = self.bags("fashionclip", "whole")
        for v, inp in todo:
            zs, fuse = zss[v], variants[v][1]
            whole = zs.predict_whole(X[:, 0])[zs.classes]
            whole.index = d.photos.photo_id
            if inp == "whole":
                pred = whole
            else:
                emb = np.load(self.emb_dir / f"fashionclip_{inp}.npy")
                index = pd.read_parquet(self.emb_dir / f"fashionclip_{inp}.index.parquet")
                items = zs.predict_items(emb, index.parser_label)[zs.classes]
                items["photo_id"] = index.photo_id.to_numpy()
                pred = items.groupby("photo_id").max().reindex(d.photos.photo_id, fill_value=0.0)
                for c in fuse:  # one-piece garments: max(item, whole photo)
                    pred[c] = np.maximum(pred[c].to_numpy(), whole[c].to_numpy())
            S = pred.reindex(columns=d.classes, fill_value=0.0).to_numpy(np.float32)  # Stockings -> 0 (not covered)
            va, te = d.idx("val"), d.idx("test")
            row = {"name": self._zs_name(v, inp), "method": "zeroshot", "model": "fashionclip", "input": inp,
                   "train_set": v, "n_noisy": 0, "seed": -1, "params": json.dumps({"fuse_whole": fuse}),
                   "grid": False, "val_mAP": mean_ap(d.Y[va], S[va], d.eval_mask),
                   **per_class_ap(d.Y[te], S[te], d.classes, d.eval_mask)}
            self.save(summarize(row, d), S[te])

    @staticmethod
    def _zs_name(variant, inp):
        return f"zeroshot|fashionclip|{inp}" + ("" if variant == "none" else f"|{variant}")

    # ------------------------------------------------------------ trained: probe / head
    def trained(self, kind, model, inp, n_noisy=None, tag="main", neg_weight=None, seeds=None):
        d, ex = self.data, self.ex
        X, P = self.bags(model, inp)
        tr, va, te = d.train_idx(n_noisy), d.idx("val"), d.idx("test")
        n_label = "all" if n_noisy is None else str(n_noisy)
        base = f"{kind}|{model}|{inp}|noisy={n_label}" + ("" if neg_weight is None else f"|neg={neg_weight}")
        common = dict(device=self.device, steps=ex["steps"], eval_every=ex["eval_every"], patience=ex["patience"], batch_size=ex["batch_size"])
        M = d.loss_mask(neg_weight)
        args = (X[tr], P[tr], d.Y[tr], M[tr], X[va], P[va], d.Y[va], d.eval_mask)

        # 1. hyperparameters: grid on verified val with seed 0 (cached as its own rows).
        #    The noisy-label curve reuses the setting chosen for the full training set.
        grid = ex["grid"][kind]
        best, best_val = None, -1
        if n_noisy is not None or neg_weight is not None:
            chosen = self.runs[(self.runs.name.str.startswith(f"{kind}|{model}|{inp}|noisy=all|seed="))]
            best = json.loads(chosen.params.iloc[0])
            grid = {}
        for values in (itertools.product(*grid.values()) if grid else []):
            params = dict(zip(grid.keys(), values))
            name = f"{base}|grid|{json.dumps(params, sort_keys=True)}"
            if self.done(name):
                val = float(self.runs.loc[self.runs.name == name, "val_mAP"].iloc[0])
            else:
                t = time.time()
                res = train(kind, *args, seed=0, **common, **params)
                val = res.val_map
                S = predict(res.model, X[te], P[te])
                row = {"name": name, "method": kind, "model": model, "input": inp, "train_set": tag,
                       "n_noisy": len(tr) - len(d.idx("train")), "seed": 0, "params": json.dumps(params),
                       "grid": True, "best_step": res.best_step, "val_mAP": val, "sec": time.time() - t,
                       **per_class_ap(d.Y[te], S, d.classes, d.eval_mask)}
                self.save(summarize(row, d))
            if val > best_val:
                best, best_val = params, val

        # 2. final runs: chosen hyperparameters, every seed
        for seed in (ex["seeds"] if seeds is None else seeds):
            name = f"{base}|seed={seed}"
            if self.done(name):
                continue
            t = time.time()
            res = train(kind, *args, seed=seed, **common, **best)
            S = predict(res.model, X[te], P[te])
            row = {"name": name, "method": kind, "model": model, "input": inp, "train_set": tag,
                   "n_noisy": len(tr) - len(d.idx("train")), "seed": seed, "neg_weight": neg_weight,
                   "params": json.dumps(best),
                   "grid": False, "best_step": res.best_step, "val_mAP": res.val_map, "sec": time.time() - t,
                   **per_class_ap(d.Y[te], S, d.classes, d.eval_mask)}
            self.save(summarize(row, d), S)
            if seed == 0:
                torch.save({"state_dict": res.model.state_dict(), "kind": kind, "params": best,
                            "dim": X.shape[2], "n_slots": X.shape[1], "n_classes": len(d.classes),
                            "classes": d.classes, "slots": self.slots, "model": model, "input": inp,
                            "history": res.history},
                           self.out / "models" / f"{base.replace('|', '__')}.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["zeroshot", "probe", "head", "curve", "negw"])
    ap.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    r = Runner(cfg, resolve(cfg["experiments"]["out"]))
    d = r.data
    print(f"train {len(d.train_idx())} photos ({len(d.idx('train'))} verified + {len(d.noisy_order)} noisy), "
          f"val {len(d.idx('val'))}, test {len(d.idx('test'))}; scored classes: {int(d.eval_mask.sum())}")
    if "zeroshot" in args.only:
        print("== zero-shot"); r.zeroshot()
    w = cfg["experiments"].get("neg_weight")  # None = a missing noisy tag is a full negative
    for kind, inputs in [("probe", INPUTS), ("head", INPUTS + ["mask+whole"])]:
        if kind not in args.only:
            continue
        print(f"== {kind}")
        for m, i in itertools.product(MODELS, inputs):
            # hyperparameter grid with full negatives; then the main runs with weak negatives (same settings)
            r.trained(kind, m, i, tag="main" if w is None else "full_neg")
            if w is not None:
                r.trained(kind, m, i, neg_weight=w, tag="main")
    if "curve" in args.only:
        print("== how much do the noisy labels help?")
        ex = cfg["experiments"]
        inp = ex["curve_input"]
        if inp == "auto":  # chosen on validation, never on test
            # restricted to inputs every method has (zero-shot / probe have no mask+whole), so the
            # probe, head and zero-shot reference in the curve are compared on the same input
            heads = r.runs[(r.runs.method == "head") & (r.runs.model == ex["curve_model"]) & (r.runs.train_set == "main")
                           & ~r.runs.grid.fillna(False).astype(bool) & r.runs.input.isin(INPUTS)]
            inp = heads.groupby("input").val_mAP.mean().idxmax()
            print(f"curve input (best validation mAP): {inp}")
        for kind in ["probe", "head"]:
            for n in ex["label_curve"]:
                r.trained(kind, ex["curve_model"], inp, n_noisy=n, tag="curve", neg_weight=w if n else None)
                if w is not None and n:  # the same curve with full negatives, for comparison
                    r.trained(kind, ex["curve_model"], inp, n_noisy=n, tag="curve_full_neg")
    if "negw" in args.only:
        print("== missing noisy tag = unknown (down-weighted negatives)")
        ex = cfg["experiments"]
        m = ex["curve_model"]
        for kind, inp in [tuple(x.split(":")) for x in ex["negw_runs"]]:
            # w chosen on validation with seed 0, then the remaining seeds for the chosen w
            for w in ex["neg_weights"]:
                r.trained(kind, m, inp, neg_weight=w, tag="negw", seeds=[0])
            rows = r.runs[(r.runs.method == kind) & (r.runs.model == m) & (r.runs.input == inp)
                          & r.runs.name.str.contains("|noisy=all|neg=", regex=False) & (r.runs.seed == 0)
                          & r.runs.neg_weight.isin(ex["neg_weights"])]
            w = float(rows.sort_values("val_mAP").neg_weight.iloc[-1])
            print(f"  {kind} {inp}: chosen neg weight {w} (val)")
            r.trained(kind, m, inp, neg_weight=w, tag="negw")
            # baseline: verified train photos only (same name as the curve's noisy=0 rows, so reused if present)
            r.trained(kind, m, inp, n_noisy=0, tag="verified_only")


if __name__ == "__main__":
    main()
