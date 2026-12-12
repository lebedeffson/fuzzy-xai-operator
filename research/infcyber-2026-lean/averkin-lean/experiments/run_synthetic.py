"""Synthetic experiments for the explanation-sufficiency paper.

Theory:
  T(a,b) = max(0, a+b-1)          Lukasiewicz t-norm
  R(a,b) = min(1, 1-a+b)          residuum
  F(p,h) = min_{w} R(p(w), h(w))  = 1 - max(0, max_w (p(w) - h(w)))

Composition bound:  F(p,r) >= T(F(p,h), F(h,r)).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
GRID = np.linspace(0.0, 1.0, 101)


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


def step(rng: random.Random) -> np.ndarray:
    t = rng.uniform(0.05, 0.95)
    return (GRID >= t).astype(float)


def random_predicate(rng: random.Random) -> np.ndarray:
    return rng.choice([trapezoid, triangle, step])(rng)


def deficit(p: np.ndarray, h: np.ndarray) -> float:
    """max_w (p(w) - h(w)) clipped at 0: sufficiency deficit."""
    return float(max(0.0, float(np.max(p - h))))


def F(p: np.ndarray, h: np.ndarray) -> float:
    return max(0.0, 1.0 - deficit(p, h))


def T(a: float, b: float) -> float:
    return max(0.0, a + b - 1.0)


def main() -> None:
    rng = random.Random(20260512)
    n_triples = 50_000
    violations = 0
    equal = 0
    slacks: list[float] = []
    non_sat = 0
    non_sat_equal = 0
    non_sat_criterion = 0
    sat = 0
    sat_equal = 0
    general_agreement = 0
    raw_nonnegative = 0
    common_agreement = 0
    common_count = 0

    for _ in range(n_triples):
        p, h, r = (random_predicate(rng) for _ in range(3))
        fph, fhr, fpr = F(p, h), F(h, r), F(p, r)
        bound = T(fph, fhr)
        slack = fpr - bound
        slacks.append(slack)
        if slack < -1e-12:
            violations += 1
        d1 = float(np.max(p - h))
        d2 = float(np.max(h - r))
        d12 = float(np.max(p - r))
        a1, a2, a12 = max(0.0, d1), max(0.0, d2), max(0.0, d12)
        eq = abs(slack) <= 1e-12
        pred_eq = ((a1 + a2 <= 1.0 + 1e-12 and abs(a12 - a1 - a2) <= 1e-12) or
                   (a1 + a2 >= 1.0 - 1e-12 and abs(a12 - 1.0) <= 1e-12))
        general_agreement += int(eq == pred_eq)
        if min(d1,d2,d12) >= 0 and d1+d2 < 1.0-1e-12:
            common_count += 1
            common = bool(np.any(((p-h) >= d1-1e-12) & ((h-r) >= d2-1e-12)))
            common_agreement += int(eq == common)
        raw_nonnegative += int(min(d1,d2,d12) >= 0)
        if a1 + a2 >= 1.0 - 1e-12:
            # saturated regime: bound is 0, F(p,r) >= 0 always
            sat += 1
            if abs(slack) <= 1e-12:
                equal += 1
                sat_equal += 1
        else:
            non_sat += 1
            if abs(slack) <= 1e-12:
                equal += 1
                non_sat_equal += 1
                mask1 = (p - h) >= d1 - 1e-12
                mask2 = (h - r) >= d2 - 1e-12
                if bool(np.any(mask1 & mask2)):
                    non_sat_criterion += 1

    slacks_arr = np.array(slacks)
    synthetic = {
        "n_triples": n_triples,
        "violations": violations,
        "equality_rate": equal / n_triples,
        "saturated_share": sat / n_triples,
        "equality_rate_saturated": (sat_equal / sat) if sat else None,
        "equality_rate_non_saturated": (non_sat_equal / non_sat) if non_sat else None,
        # Historical one-way conditional rate, not an iff check; see common_maximizer_agreement.
        "equality_criterion_agreement": (non_sat_criterion / non_sat_equal) if non_sat_equal else None,
        "general_equality_agreement": general_agreement / n_triples,
        "common_maximizer_cases": common_count,
        "common_maximizer_agreement": common_agreement / common_count if common_count else None,
        "all_raw_deficits_nonnegative": raw_nonnegative,
        "mean_slack": float(slacks_arr.mean()),
        "median_slack": float(np.median(slacks_arr)),
        "p95_slack": float(np.quantile(slacks_arr, 0.95)),
        "max_slack": float(slacks_arr.max()),
    }

    # chains
    chain_results = {}
    for n in (2, 3, 5, 10):
        viol = 0
        sl: list[float] = []
        for _ in range(5_000):
            preds = [random_predicate(rng) for _ in range(n + 1)]
            fs = [F(preds[i], preds[i + 1]) for i in range(n)]
            actual = F(preds[0], preds[-1])
            bound = max(0.0, sum(fs) - (n - 1))
            sl.append(actual - bound)
            if actual + 1e-12 < bound:
                viol += 1
        arr = np.array(sl)
        chain_results[str(n)] = {
            "violations": viol,
            "mean_slack": float(arr.mean()),
            "median_slack": float(np.median(arr)),
            "p95_slack": float(np.quantile(arr, 0.95)),
        }

    out = {"triples": synthetic, "chains": chain_results}
    (ROOT / "results_synthetic.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
