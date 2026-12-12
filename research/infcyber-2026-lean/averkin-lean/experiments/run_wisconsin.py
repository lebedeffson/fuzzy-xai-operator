"""Breast Cancer Wisconsin: leakage effect and explanation sufficiency."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent


def cv_accuracy(leaky: bool, seed: int) -> tuple[np.ndarray, np.ndarray]:
    X, y = load_breast_cancer(return_X_y=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    accs, preds = [], []
    for train, test in skf.split(X, y):
        if leaky:
            scaler = StandardScaler().fit(X)  # fitted on ALL data: leakage
            clf = LogisticRegression(max_iter=2000).fit(scaler.transform(X[train]), y[train])
            pred = clf.predict(scaler.transform(X[test]))
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            clf.fit(X[train], y[train])
            pred = clf.predict(X[test])
        accs.append(float((pred == y[test]).mean()))
        preds.append((test, pred, y[test]))
    return np.array(accs), preds


def mcnemar(paired_a: np.ndarray, paired_b: np.ndarray, truth: np.ndarray) -> float:
    a_ok, b_ok = paired_a == truth, paired_b == truth
    n01 = int(np.sum(a_ok & ~b_ok))
    n10 = int(np.sum(~a_ok & b_ok))
    if n01 + n10 == 0:
        return 1.0
    return float(stats.binomtest(n01, n01 + n10, 0.5).pvalue)


def concept_memberships(X: np.ndarray, idx: list[int], train: np.ndarray) -> np.ndarray:
    cols = X[:, idx]
    lo = cols[train].min(axis=0)
    hi = cols[train].max(axis=0)
    span = np.where(hi == lo, 1.0, hi-lo)
    return np.clip((cols - lo) / span, 0.0, 1.0)


def sufficiency_experiment(seed: int = 0, n_points: int = 200) -> dict:
    X, y = load_breast_cancer(return_X_y=True)
    idx = [0, 1, 10]  # mean radius, mean texture, mean concavity
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    train, test = next(iter(skf.split(X, y)))
    C = concept_memberships(X, idx, train)
    clf = LogisticRegression(max_iter=2000).fit(C[train], y[train])

    rng = np.random.default_rng(seed)
    pick = rng.choice(test, size=min(n_points, len(test)), replace=False)
    fs = []
    delta = 0.1
    grid = np.linspace(0.0, 1.0, 21)
    for i in pick:
        base = C[i]
        axes = [grid[(grid >= max(0.0, b - delta)) & (grid <= min(1.0, b + delta))] for b in base]
        mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        proba = clf.predict_proba(mesh)
        cls = int(np.argmax(clf.predict_proba(base.reshape(1, -1))[0]))
        # e = membership of the local neighbourhood, r = confidence in the base decision
        fs.append(float(proba[:, cls].min()))
    fs_arr = np.array(fs)
    return {
        "n_explained_points": int(len(fs_arr)),
        "mean_F": float(fs_arr.mean()),
        "median_F": float(np.median(fs_arr)),
        "share_F_ge_0.8": float((fs_arr >= 0.8).mean()),
        "share_F_ge_0.95": float((fs_arr >= 0.95).mean()),
        "min_F": float(fs_arr.min()),
        "max_F": float(fs_arr.max()),
    }


def feature_selection_leakage(seed: int = 0, k: int = 10) -> dict:
    """Classic optimistic bias: feature selection fitted on all data."""
    from sklearn.feature_selection import SelectKBest, f_classif

    X, y = load_breast_cancer(return_X_y=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    leaky, correct = [], []
    for train, test in skf.split(X, y):
        sel = SelectKBest(f_classif, k=k).fit(X, y)          # leak: sees test labels
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(sel.transform(X[train]), y[train])
        leaky.append(float((clf.predict(sel.transform(X[test])) == y[test]).mean()))

        pipe = make_pipeline(SelectKBest(f_classif, k=k), StandardScaler(),
                             LogisticRegression(max_iter=2000)).fit(X[train], y[train])
        correct.append(float((pipe.predict(X[test]) == y[test]).mean()))
    return {"leaky_fs_accuracy": float(np.mean(leaky)),
            "correct_fs_accuracy": float(np.mean(correct)),
            "difference": float(np.mean(leaky) - np.mean(correct))}


def noise_leakage_demo(seed: int = 0, n: int = 80, p: int = 200, k: int = 5) -> dict:
    """Controlled setting where leakage must inflate accuracy: pure-noise features."""
    from sklearn.feature_selection import SelectKBest, f_classif

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = rng.integers(0, 2, size=n)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    leaky, correct = [], []
    for train, test in skf.split(X, y):
        sel = SelectKBest(f_classif, k=k).fit(X, y)
        clf = LogisticRegression(max_iter=2000).fit(sel.transform(X[train]), y[train])
        leaky.append(float((clf.predict(sel.transform(X[test])) == y[test]).mean()))

        pipe = make_pipeline(SelectKBest(f_classif, k=k),
                             LogisticRegression(max_iter=2000)).fit(X[train], y[train])
        correct.append(float((pipe.predict(X[test]) == y[test]).mean()))
    return {"leaky_accuracy": float(np.mean(leaky)),
            "correct_accuracy": float(np.mean(correct)),
            "inflation": float(np.mean(leaky) - np.mean(correct))}


def wine_sufficiency(seed: int = 0, n_points: int = 150) -> dict:
    """Second dataset: Wine, same local-sufficiency protocol."""
    from sklearn.datasets import load_wine

    X, y = load_wine(return_X_y=True)
    idx = [0, 1, 9]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    train, test = next(iter(skf.split(X, y)))
    C = concept_memberships(X, idx, train)
    clf = LogisticRegression(max_iter=4000).fit(C[train], y[train])

    rng = np.random.default_rng(seed)
    pick = rng.choice(test, size=min(n_points, len(test)), replace=False)
    fs = []
    delta = 0.1
    grid = np.linspace(0.0, 1.0, 21)
    for i in pick:
        base = C[i]
        axes = [grid[(grid >= max(0.0, b - delta)) & (grid <= min(1.0, b + delta))] for b in base]
        mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        proba = clf.predict_proba(mesh)
        cls = int(np.argmax(clf.predict_proba(base.reshape(1, -1))[0]))
        fs.append(float(proba[:, cls].min()))
    arr = np.array(fs)
    return {
        "dataset": "wine",
        "n_explained_points": int(len(arr)),
        "mean_F": float(arr.mean()),
        "median_F": float(np.median(arr)),
        "share_F_ge_0.8": float((arr >= 0.8).mean()),
    }


def main() -> None:
    leaky_accs, correct_accs = [], []
    leaky_all, correct_all, truths = [], [], []
    for seed in range(10):
        a, preds_a = cv_accuracy(True, seed)
        b, preds_b = cv_accuracy(False, seed)
        leaky_accs.append(a.mean())
        correct_accs.append(b.mean())
        for (t, pa, ya), (_, pb, _) in zip(preds_a, preds_b):
            leaky_all.append(pa)
            correct_all.append(pb)
            truths.append(ya)
    leaky_all = np.concatenate(leaky_all)
    correct_all = np.concatenate(correct_all)
    truth = np.concatenate(truths)

    diff = np.array(leaky_accs) - np.array(correct_accs)
    t_stat, t_p = stats.ttest_rel(leaky_accs, correct_accs)
    w_stat, w_p = stats.wilcoxon(leaky_accs, correct_accs)

    # McNemar on pooled out-of-fold predictions (same folds, paired)
    p_mc = mcnemar(leaky_all, correct_all, truth)

    out = {
        "leaky_accuracy_mean": float(np.mean(leaky_accs)),
        "leaky_accuracy_std": float(np.std(leaky_accs, ddof=1)),
        "correct_accuracy_mean": float(np.mean(correct_accs)),
        "correct_accuracy_std": float(np.std(correct_accs, ddof=1)),
        "mean_paired_difference": float(diff.mean()),
        "difference_ci95": [
            float(diff.mean() - 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))),
            float(diff.mean() + 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))),
        ],
        "paired_t_p": float(t_p),
        "wilcoxon_p": float(w_p),
        "mcnemar_p": p_mc,
        "n_repeats": 10,
        "feature_selection_leakage": feature_selection_leakage(),
        "noise_leakage_demo": noise_leakage_demo(),
        "sufficiency": sufficiency_experiment(),
        "wine_sufficiency": wine_sufficiency(),
    }
    (ROOT / "results_wisconsin.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
