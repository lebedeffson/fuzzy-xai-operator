"""External baselines for sufficiency checking + multi-dataset sufficiency.

Ground truth: F >= 0.8 on a neighbourhood grid (exact check).
Baselines:
  point     - check only the explained point;
  mc25/mc100- Monte-Carlo estimate of the minimum with 25/100 samples;
  confident - accept if the base confidence >= 0.8 (no locality check);
  stability - accept if 100 random samples keep the predicted class;
  attr      - accept if zeroing the top concept changes the probability by < 0.2.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
THRESH = 0.8

DATASETS = {
    "breast_cancer": load_breast_cancer,
    "wine": load_wine,
    "iris": load_iris,
    "digits": load_digits,
}


def memberships(X: np.ndarray, idx: list[int], train: np.ndarray) -> np.ndarray:
    cols = X[:, idx]
    lo, hi = cols[train].min(axis=0), cols[train].max(axis=0)
    span = np.where(hi - lo == 0, 1.0, hi - lo)
    return np.clip((cols - lo) / span, 0.0, 1.0)


def run_dataset(name: str, n_points: int = 80, seed: int = 0) -> dict:
    X, y = DATASETS[name](return_X_y=True)
    idx = list(range(3))
    train, test = train_test_split(np.arange(len(y)), test_size=0.3, random_state=seed, stratify=y)
    C = memberships(X, idx, train)
    Xtr, Xte, ytr, yte = C[train], C[test], y[train], y[test]
    clf = LogisticRegression(max_iter=4000).fit(Xtr, ytr)
    rng = np.random.default_rng(seed)

    grid = np.linspace(0.0, 1.0, 11)
    delta = 0.1
    pick = rng.choice(len(Xte), size=min(n_points, len(Xte)), replace=False)

    exact, point, mc25, mc100, conf, stab, attr = [], [], [], [], [], [], []
    grid_sizes = []
    for i in pick:
        base = Xte[i]
        axes = [grid[(grid >= max(0.0, b - delta)) & (grid <= min(1.0, b + delta))] for b in base]
        mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        grid_sizes.append(len(mesh))
        proba = clf.predict_proba(mesh)
        cls = int(np.argmax(clf.predict_proba(base.reshape(1, -1))[0]))
        f_exact = float(proba[:, cls].min())

        p_base = float(clf.predict_proba(base.reshape(1, -1))[0, cls])

        def mc(m: int) -> float:
            idxs = rng.integers(0, len(mesh), size=m)
            return float(proba[idxs, cls].min())

        def stability_check() -> bool:
            idxs = rng.integers(0, len(mesh), size=100)
            preds = clf.predict(mesh[idxs])
            return bool(np.all(preds == preds[0]))

        def attr_check() -> bool:
            alt = base.copy()
            alt[0] = 0.0
            p_alt = float(clf.predict_proba(alt.reshape(1, -1))[0, cls])
            return abs(p_alt - p_base) < 0.2

        exact.append(f_exact)
        point.append(p_base)
        mc25.append(mc(25))
        mc100.append(mc(100))
        conf.append(p_base)
        stab.append(1.0 if stability_check() else 0.0)
        attr.append(1.0 if attr_check() else 0.0)

    exact_arr = np.array(exact)
    truth_bad = exact_arr < THRESH
    truth_good = ~truth_bad

    methods = {
        "point": np.array(point),
        "mc25": np.array(mc25),
        "mc100": np.array(mc100),
        "confident": np.array(conf),
        "stability": np.array(stab),
        "attribution": np.array(attr),
    }
    calls = {"point": 1.0, "mc25": 26.0, "mc100": 101.0, "confident": 1.0,
             "stability": 101.0, "attribution": 2.0}

    out_methods = {}
    for key, vals in methods.items():
        accept = vals >= THRESH
        fa = float(np.mean(accept[truth_bad])) if truth_bad.any() else None
        fr = float(np.mean(~accept[truth_good])) if truth_good.any() else None
        out_methods[key] = {
            "false_acceptance": fa,
            "false_acceptance_count": int((accept & truth_bad).sum()),
            "false_rejection": fr,
            "sample_budget_including_base": calls[key],
        }

    return {
        "dataset": name,
        "grid_size_mean": float(np.mean(grid_sizes)),
        "grid_size_max": int(max(grid_sizes)),
        "n_grid_insufficient": int(truth_bad.sum()),
        "n_points": int(len(exact_arr)),
        "mean_F": float(exact_arr.mean()),
        "median_F": float(np.median(exact_arr)),
        "share_F_ge_0.8": float((exact_arr >= THRESH).mean()),
        "insufficient_share": float(truth_bad.mean()),
        "methods": out_methods,
    }


def main() -> None:
    results = {}
    for name in DATASETS:
        results[name] = run_dataset(name)
        print(name, results[name]["mean_F"], results[name]["share_F_ge_0.8"])
    (ROOT / "results_baselines.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2)[:1200])


if __name__ == "__main__":
    main()
