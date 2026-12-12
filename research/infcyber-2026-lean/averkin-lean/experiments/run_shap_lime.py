"""Реальные объяснения SHAP и LIME: чувствительность к области и второй датасет.

Области объяснения:
  up1/up3/up5 - ведущие k признаков не ниже наблюдённых;
  sym3        - ведущие 3 признака в пределах +-0.5 sigma;
  all10       - все признаки в пределах +-0.5 sigma.
"""
from __future__ import annotations

import json
from math import comb, factorial
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
THRESH = 0.8
N_FEATURES = 10

DATASETS = {"breast_cancer": load_breast_cancer, "wine": load_wine}


def shapley(clf, x: np.ndarray, base: np.ndarray, cls: int) -> np.ndarray:
    n = len(x)
    masks = np.arange(2 ** n)
    bits = ((masks[:, None] >> np.arange(n)[None, :]) & 1).astype(bool)
    X = np.where(bits, x[None, :], base[None, :])
    vals = clf.predict_proba(X)[:, cls]
    phi = np.zeros(n)
    for j in range(n):
        total = 0.0
        for mask in range(2 ** n):
            if (mask >> j) & 1:
                continue
            size = bin(mask).count("1")
            w = factorial(size) * factorial(n - size - 1) / factorial(n)
            total += w * (vals[mask | (1 << j)] - vals[mask])
        phi[j] = total
    return phi


def lime(clf, x: np.ndarray, base: np.ndarray, cls: int, rng, n_samples: int = 2000) -> np.ndarray:
    n = len(x)
    masks = rng.integers(0, 2, size=(n_samples, n))
    X = np.where(masks.astype(bool), x[None, :], base[None, :])
    y = clf.predict_proba(X)[:, cls]
    dist = np.sum((masks - 1) ** 2, axis=1) / n
    w = np.exp(-(dist ** 2) / 0.25)
    A = np.hstack([masks, np.ones((n_samples, 1))])
    Aw = A * w[:, None]
    coef, *_ = np.linalg.lstsq(Aw.T @ A + 1e-6 * np.eye(n + 1), Aw.T @ y, rcond=None)
    return coef[:n]


def region_sample(x, mean, std, feats, mode, rng, n=3000):
    S = rng.normal(mean, std, size=(n, len(x)))
    for j in feats:
        if mode == "up":
            S[:, j] = x[j] + np.abs(rng.normal(0.0, 0.1, size=n))
        else:  # sym
            S[:, j] = x[j] + rng.normal(0.0, 0.5 * std[j], size=n)
    return S


def run_dataset(name: str, n_points: int = 25, seed: int = 0) -> dict:
    X, y = DATASETS[name](return_X_y=True)
    X = X[:, :N_FEATURES]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, random_state=seed).fit(Xtr, ytr)
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-9
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(Xte), size=min(n_points, len(Xte)), replace=False)

    regions = {
        "up1": (1, "up"),
        "up3": (3, "up"),
        "up5": (5, "up"),
        "sym3": (3, "sym"),
        "all10": (10, "sym"),
    }
    acc = {r: {"shap": [], "lime": [], "random": []} for r in regions}

    for i in pick:
        x = Xte[i]
        cls = int(clf.predict(x.reshape(1, -1))[0])
        phi = shapley(clf, x, mean, cls)
        beta = lime(clf, x, mean, cls, rng)
        for rname, (k, mode) in regions.items():
            top_shap = list(np.argsort(phi)[-k:])
            top_lime = list(np.argsort(beta)[-k:])
            top_rand = list(rng.choice(len(x), size=k, replace=False))
            for tag, feats in (("shap", top_shap), ("lime", top_lime), ("random", top_rand)):
                S = region_sample(x, mean, std, feats, mode, rng)
                acc[rname][tag].append(float(clf.predict_proba(S)[:, cls].min()))

    out = {"dataset": name, "n_points": int(len(pick)), "model": "RandomForest(200)",
           "regions": {}}
    for rname in regions:
        out["regions"][rname] = {
            tag: {
                "mean_F": float(np.mean(v)),
                "median_F": float(np.median(v)),
                "share_F_ge_0.8": float((np.array(v) >= THRESH).mean()),
            }
            for tag, v in acc[rname].items()
        }
    return out


def main() -> None:
    out = {name: run_dataset(name) for name in DATASETS}
    (ROOT / "results_shap_lime.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for name, d in out.items():
        for r, vals in d["regions"].items():
            print(name, r, {t: round(v["mean_F"], 3) for t, v in vals.items()})


if __name__ == "__main__":
    main()
