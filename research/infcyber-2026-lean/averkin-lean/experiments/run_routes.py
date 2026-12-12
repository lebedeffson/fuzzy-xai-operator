"""Route-level consistency restoration with full re-verification.

Two generators of explanation routes: trapezoidal and triangular predicates.
A route is a chain of fuzzy predicates h_0 .. h_k. Link i is sufficient when
F(h_{i-1}, h_i) >= theta_i = F_baseline - margin. Some components are corrupted;
a repair restores one corrupted component. Success means that the whole route
passes re-verification after the repair.
"""
from __future__ import annotations

import json
import random
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
GRID = np.linspace(0.0, 1.0, 101)
MARGIN = 0.05


def trapezoid(rng: random.Random) -> np.ndarray:
    a, b, c, d = sorted(rng.uniform(0.0, 1.0) for _ in range(4))
    if b - a < 1e-6:
        a = max(0.0, b - 1e-3)
    if d - c < 1e-6:
        d = min(1.0, c + 1e-3)
    mu = np.zeros_like(GRID)
    up = (GRID >= a) & (GRID <= b)
    mu[up] = (GRID[up] - a) / (b - a)
    plat = (GRID > b) & (GRID < c)
    mu[plat] = 1.0
    down = (GRID >= c) & (GRID <= d)
    mu[down] = (d - GRID[down]) / (d - c)
    return mu


def triangle(rng: random.Random) -> np.ndarray:
    a, b, c = sorted(rng.uniform(0.0, 1.0) for _ in range(3))
    if b - a < 1e-6:
        a = max(0.0, b - 1e-3)
    if c - b < 1e-6:
        c = min(1.0, b + 1e-3)
    mu = np.zeros_like(GRID)
    up = (GRID >= a) & (GRID <= b)
    mu[up] = (GRID[up] - a) / (b - a)
    down = (GRID > b) & (GRID <= c)
    mu[down] = (c - GRID[down]) / (c - b)
    return mu


GENERATORS = {"trapezoid": trapezoid, "triangle": triangle}


def F(p: np.ndarray, h: np.ndarray) -> float:
    return max(0.0, 1.0 - float(np.max(np.maximum(p - h, 0.0))))


def link_values(preds: list[np.ndarray]) -> list[float]:
    return [F(preds[i], preds[i + 1]) for i in range(len(preds) - 1)]


def corrupt(pred: np.ndarray, rng: random.Random) -> np.ndarray:
    factor = rng.uniform(0.4, 0.75)
    shift = rng.choice([-0.08, 0.0, 0.08])
    return np.clip(factor * np.interp(GRID, np.clip(GRID + shift, 0, 1), pred), 0.0, 1.0)


def covered(actions: set[int], violated: set[int], broken: set[int]) -> bool:
    for v in violated:
        endpoints = {v, v + 1} & broken
        if not (endpoints & actions):
            return False
    return True


def greedy_solve(violated: set[int], broken: set[int], cost: list[float]) -> set[int]:
    chosen: set[int] = set()
    left = set(violated)
    while left:
        best, best_ratio = None, None
        for j in broken:
            new = len([v for v in left if j in (v, v + 1)])
            if new == 0:
                continue
            ratio = cost[j] / new
            if best_ratio is None or ratio < best_ratio:
                best, best_ratio = j, ratio
        if best is None:
            break
        chosen.add(best)
        left = {v for v in left if best not in (v, v + 1)}
    return chosen


def exact_solve(violated: set[int], broken: set[int], cost: list[float]) -> set[int]:
    allowed = sorted(broken)
    best, best_cost = set(), None
    for r in range(len(allowed) + 1):
        for comb in combinations(allowed, r):
            if covered(set(comb), violated, broken):
                c = sum(cost[j] for j in comb)
                if best_cost is None or c < best_cost:
                    best, best_cost = set(comb), c
    return best


def local_solve(violated: set[int], broken: set[int], cost: list[float]) -> set[int]:
    chosen: set[int] = set()
    for v in violated:
        endpoints = sorted({v, v + 1} & broken)
        if endpoints:
            chosen.add(min(endpoints, key=lambda j: cost[j]))
    return chosen


def run_generator(kind: str, n_scen: int, seed: int) -> dict:
    rng = random.Random(seed)
    gen = GENERATORS[kind]
    rows = []
    false_accept = 0
    # baselines: проверка только исправленных звеньев, только нарушенных,
    # случайной половины звеньев
    fa_repaired = fa_violated = fa_sample = 0

    for _ in range(n_scen):
        k = rng.randint(4, 7)
        originals = [gen(rng) for _ in range(k)]
        base = link_values(originals)
        target = [v - MARGIN for v in base]

        broken: set[int] = set()
        preds = [p.copy() for p in originals]
        violated: set[int] = set()
        for _try in range(30):
            broken = set(rng.sample(range(k), rng.randint(1, max(1, k // 2))))
            preds = [corrupt(p, rng) if i in broken else p.copy() for i, p in enumerate(originals)]
            vals = link_values(preds)
            violated = {i for i in range(k - 1) if vals[i] < target[i]}
            if violated:
                break
        else:
            continue

        cost = [rng.uniform(1.0, 10.0) for _ in range(k)]
        exact = exact_solve(violated, broken, cost)
        greedy = greedy_solve(violated, broken, cost)
        local = local_solve(violated, broken, cost)
        full = set(broken)

        def evaluate(actions: set[int]) -> tuple[bool, float, list[float]]:
            repaired = [originals[i] if i in actions else p.copy() for i, p in enumerate(preds)]
            new_vals = link_values(repaired)
            ok = all(new_vals[i] >= target[i] - 1e-12 for i in range(k - 1))
            return ok, sum(cost[i] for i in actions), new_vals

        ok_e, c_e, vals_e = evaluate(exact)
        ok_g, c_g, _ = evaluate(greedy)
        ok_l, c_l, _ = evaluate(local)
        ok_f, c_f, _ = evaluate(full)

        def passes(idx: set[int]) -> bool:
            return all(vals_e[i] >= target[i] - 1e-12 for i in idx)

        links_repaired = {i for i in range(k - 1) if i in exact or (i + 1) in exact}
        sample_idx = {i for i in range(k - 1) if rng.random() < 0.5}
        if passes(links_repaired) and not ok_e:
            fa_repaired += 1
        if passes(violated) and not ok_e:
            fa_violated += 1
        if (passes(sample_idx) if sample_idx else True) and not ok_e:
            fa_sample += 1

        if ok_l and not ok_f:
            false_accept += 1

        rows.append(dict(
            ok_exact=ok_e, ok_greedy=ok_g, ok_local=ok_l, ok_full=ok_f,
            c_exact=c_e, c_greedy=c_g, c_local=c_l, c_full=c_f,
            opt_greedy=abs(c_g - c_e) < 1e-9,
            opt_local=abs(c_l - c_e) < 1e-9,
        ))

    def rate(key: str) -> float:
        return float(np.mean([r[key] for r in rows]))

    return {
        "generator": kind,
        "n_scenarios": len(rows),
        "success_rate": {
            "exact": rate("ok_exact"), "greedy": rate("ok_greedy"),
            "local": rate("ok_local"), "full": rate("ok_full"),
        },
        "optimality_share": {"greedy": rate("opt_greedy"), "local": rate("opt_local")},
        "normalized_cost": {
            "exact": float(np.mean([r["c_exact"] / r["c_full"] for r in rows])),
            "greedy": float(np.mean([r["c_greedy"] / r["c_full"] for r in rows])),
            "local": float(np.mean([r["c_local"] / r["c_full"] for r in rows])),
        },
        "false_accept_local": false_accept,
        "false_accept_checks": {
            "repaired_links": fa_repaired,
            "violated_links": fa_violated,
            "random_half": fa_sample,
        },
    }


def main() -> None:
    out = {kind: run_generator(kind, 120, 20260512) for kind in GENERATORS}
    (ROOT / "results_routes.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
