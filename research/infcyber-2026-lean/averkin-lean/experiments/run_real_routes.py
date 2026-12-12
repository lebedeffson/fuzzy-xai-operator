"""Реальные маршруты объяснений на исполняемом конвейере.

Конвейер: масштабирование -> случайный лес -> пороговое правило.
Ссылочное поведение задаётся корректным конвейером; дефекты — утечка
масштабирования и сдвиг порога правила. Звенья маршрута:
  L1: уверенность текущей модели объясняет уверенность эталонной;
  L2: вывод текущего правила объясняет вывод эталонного.
"""
from __future__ import annotations

import json
import random
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
THETA = 0.9


def F(p: np.ndarray, h: np.ndarray) -> float:
    return max(0.0, 1.0 - float(np.max(np.maximum(p - h, 0.0))))


def main() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    scaler = StandardScaler().fit(Xtr)
    clf = RandomForestClassifier(n_estimators=200, random_state=0).fit(
        scaler.transform(Xtr), ytr
    )
    leaky = StandardScaler().fit(X[:100])
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-9

    rng = random.Random(20260512)
    t_ref = 0.5
    rows = []
    fa = 0  # partial verification of local repair (not a detector for provenance leakage)

    for _ in range(120):
        i = rng.randrange(len(Xte))
        x = Xte[i]
        cls = int(clf.predict(scaler.transform(x.reshape(1, -1)))[0])
        local_rng = np.random.default_rng(rng.randrange(10**9))
        S = x + 0.3 * std * local_rng.normal(size=(200, len(x)))

        prob_ok = clf.predict_proba(scaler.transform(S))[:, cls]
        prob_leak = clf.predict_proba(leaky.transform(S))[:, cls]
        rule_ok = (prob_ok >= t_ref).astype(float)

        defects = set()
        if rng.random() < 0.5:
            defects.add("scaler")
        if rng.random() < 0.5:
            defects.add("threshold")
        if not defects:
            defects.add(rng.choice(["scaler", "threshold"]))
        t_def = t_ref - (0.15 if "threshold" in defects else 0.0)

        def compute(actions: set[str]) -> tuple[bool, float, list[float]]:
            leak = "scaler" in defects and "scaler" not in actions
            t_cur = t_def if ("threshold" in defects and "threshold" not in actions) else t_ref
            pm = prob_leak if leak else prob_ok
            rule_cur = (pm >= t_cur).astype(float)
            vals = [F(pm, prob_ok), F(rule_cur, rule_ok)]
            ok = all(v >= THETA - 1e-12 for v in vals)
            return ok, sum(cost[a] for a in actions), vals

        cost = {"scaler": rng.uniform(3.0, 10.0), "threshold": rng.uniform(1.0, 3.0)}
        _, _, base_vals = compute(set())
        violated = {j for j, v in enumerate(base_vals) if v < THETA}

        all_actions = ["scaler", "threshold"]
        exact, best = set(), None
        for r in range(3):
            for comb in combinations(all_actions, r):
                ok, c, _ = compute(set(comb))
                if ok and (best is None or c < best):
                    exact, best = set(comb), c
        if best is None:
            exact = set(all_actions)

        def local_solve() -> set[str]:
            chosen: set[str] = set()
            for j in violated:
                chosen.add("scaler" if j == 0 else
                           min(["scaler", "threshold"], key=lambda a: cost[a]))
            return chosen

        local = local_solve()
        ok_e, c_e, _ = compute(exact)
        ok_l, c_l, vals_l = compute(local)
        ok_f, c_f, _ = compute(set(all_actions))

        if violated and all(vals_l[j] >= THETA - 1e-12 for j in violated) and not ok_l:
            fa += 1

        _, c_def, _ = compute(defects)
        rows.append(dict(n_violated=len(violated), c_defects=c_def, ok_exact=ok_e, ok_local=ok_l,
                         ok_full=ok_f, c_exact=c_e, c_local=c_l, c_full=c_f,
                         optimal=abs(c_e - min(c_e, c_l, c_f)) < 1e-9))

    selected = [r for r in rows if r["n_violated"] > 0]
    out = {
        "n_initial_violated": len(selected),
        "conditional_violated": {
            "n": len(selected),
            "success_exact": float(np.mean([r["ok_exact"] for r in selected])),
            "success_local": float(np.mean([r["ok_local"] for r in selected])),
            "cost_exact_vs_all_actions": float(np.mean([r["c_exact"] / r["c_full"] for r in selected])),
            "cost_exact_vs_injected_defects": float(np.mean([r["c_exact"] / r["c_defects"] for r in selected])),
            "cost_local_vs_injected_defects": float(np.mean([r["c_local"] / r["c_defects"] for r in selected])),
        },
        "cost_exact_vs_injected_defects_all": float(np.mean([r["c_exact"] / r["c_defects"] for r in rows])),
        "n_scenarios": len(rows),
        "mean_violated_links": float(np.mean([r["n_violated"] for r in rows])),
        "success_rate": {
            "exact": float(np.mean([r["ok_exact"] for r in rows])),
            "local": float(np.mean([r["ok_local"] for r in rows])),
            "full": float(np.mean([r["ok_full"] for r in rows])),
        },
        "normalized_cost": {
            "exact": float(np.mean([r["c_exact"] / r["c_full"] for r in rows])),
            "local": float(np.mean([r["c_local"] / r["c_full"] for r in rows])),
        },
        "optimality_share": float(np.mean([r["optimal"] for r in rows])),
        "false_accept_violated_check": fa,
    }
    (ROOT / "results_real_routes.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
