"""Diagnostic-cut experiment: weighted set cover instances.

Methods compared: exact ILP, cost-per-newly-covered greedy, local per-condition
greedy, full restore.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, milp

ROOT = Path(__file__).resolve().parent
rng = np.random.default_rng(20260512)


def make_instance(n_cond: int, n_act: int, r: random.Random) -> tuple[list[set[int]], list[float]]:
    sets: list[set[int]] = []
    for _ in range(n_act):
        k = r.randint(1, min(6, n_cond))
        sets.append(set(r.sample(range(n_cond), k)))
    for j in range(n_cond):  # guarantee coverage
        if not any(j in s for s in sets):
            sets[r.randrange(n_act)].add(j)
    costs = [float(r.uniform(1.0, 10.0)) for _ in range(n_act)]
    return sets, costs


def exact(sets: list[set[int]], costs: list[float], n_cond: int) -> tuple[float, list[int]]:
    n = len(sets)
    A = np.zeros((n_cond, n), dtype=float)
    for j in range(n_cond):
        for i, s in enumerate(sets):
            A[j, i] = 1.0 if j in s else 0.0
    res = milp(
        c=np.array(costs),
        constraints=LinearConstraint(A, lb=np.ones(n_cond), ub=np.full(n_cond, np.inf)),
        integrality=np.ones(n),
        bounds=(0, 1),
    )
    if not res.success:
        raise RuntimeError(res.message)
    chosen = [i for i, v in enumerate(res.x) if v > 0.5]
    return float(res.fun), chosen


def greedy(sets: list[set[int]], costs: list[float], n_cond: int) -> tuple[float, list[int]]:
    uncovered = set(range(n_cond))
    chosen: list[int] = []
    total = 0.0
    while uncovered:
        best, best_ratio = None, None
        for i, s in enumerate(sets):
            new = len(s & uncovered)
            if new == 0:
                continue
            ratio = costs[i] / new
            if best_ratio is None or ratio < best_ratio:
                best, best_ratio = i, ratio
        if best is None:
            break
        chosen.append(best)
        total += costs[best]
        uncovered -= sets[best]
    return total, chosen


def local(sets: list[set[int]], costs: list[float], n_cond: int) -> tuple[float, list[int]]:
    chosen: set[int] = set()
    for j in range(n_cond):
        cand = [(costs[i], i) for i, s in enumerate(sets) if j in s]
        if cand:
            chosen.add(min(cand)[1])
    return sum(costs[i] for i in chosen), sorted(chosen)


def full(sets: list[set[int]], costs: list[float], n_cond: int) -> tuple[float, list[int]]:
    return float(sum(costs)), list(range(len(sets)))


def bootstrap_ci(x: np.ndarray, n: int = 10_000) -> tuple[float, float]:
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    r = random.Random(20260512)
    n_inst = 120
    rows = []
    t_exact = t_greedy = t_local = t_full = 0.0

    for _ in range(n_inst):
        n_cond = r.randint(10, 25)
        n_act = r.randint(8, 20)
        sets, costs = make_instance(n_cond, n_act, r)

        t0 = time.perf_counter(); c_ex, ch_ex = exact(sets, costs, n_cond); t_exact += time.perf_counter() - t0
        t0 = time.perf_counter(); c_gr, ch_gr = greedy(sets, costs, n_cond); t_greedy += time.perf_counter() - t0
        t0 = time.perf_counter(); c_lo, ch_lo = local(sets, costs, n_cond); t_local += time.perf_counter() - t0
        t0 = time.perf_counter(); c_fu, ch_fu = full(sets, costs, n_cond); t_full += time.perf_counter() - t0

        covered = lambda ch: set().union(*[sets[i] for i in ch]) if ch else set()
        rows.append(
            dict(
                n_cond=n_cond, n_act=n_act, c_exact=c_ex, c_greedy=c_gr, c_local=c_lo, c_full=c_fu,
                opt_greedy=abs(c_gr - c_ex) < 1e-9,
                opt_local=abs(c_lo - c_ex) < 1e-9,
                opt_full=abs(c_fu - c_ex) < 1e-9,
                cov_exact=len(covered(ch_ex)) == n_cond,
                cov_greedy=len(covered(ch_gr)) == n_cond,
                cov_local=len(covered(ch_lo)) == n_cond,
                cov_full=len(covered(ch_fu)) == n_cond,
                opt_gap_greedy=c_gr / c_ex,
                opt_gap_local=c_lo / c_ex,
            )
        )

    def arr(key: str) -> np.ndarray:
        return np.array([row[key] for row in rows], dtype=float)

    summary = {
        "n_instances": n_inst,
        "optimality_share": {
            "exact": 1.0,
            "greedy": float(arr("opt_greedy").mean()),
            "local": float(arr("opt_local").mean()),
            "full": float(arr("opt_full").mean()),
        },
        "coverage_share": {
            "exact": float(arr("cov_exact").mean()),
            "greedy": float(arr("cov_greedy").mean()),
            "local": float(arr("cov_local").mean()),
            "full": float(arr("cov_full").mean()),
        },
        "normalized_cost": {
            "exact": float((arr("c_exact") / arr("c_full")).mean()),
            "greedy": float((arr("c_greedy") / arr("c_full")).mean()),
            "local": float((arr("c_local") / arr("c_full")).mean()),
            "full": 1.0,
        },
        "normalized_cost_ci": {
            m: bootstrap_ci(arr("c_" + m) / arr("c_full")) for m in ("greedy", "local")
        },
        "mean_runtime_ms": {
            "exact": 1000 * t_exact / n_inst,
            "greedy": 1000 * t_greedy / n_inst,
            "local": 1000 * t_local / n_inst,
            "full": 1000 * t_full / n_inst,
        },
        "mean_opt_gap_greedy": float(arr("opt_gap_greedy").mean()),
        "mean_opt_gap_local": float(arr("opt_gap_local").mean()),
    }

    # scalability: greedy only on larger instances
    scale = {}
    for n_cond in (25, 50, 100, 200):
        times, ratios = [], []
        for _ in range(20):
            n_act = max(10, n_cond // 2)
            sets, costs = make_instance(n_cond, n_act, r)
            t0 = time.perf_counter()
            c_gr, ch = greedy(sets, costs, n_cond)
            times.append(1000 * (time.perf_counter() - t0))
            if n_cond <= 50:
                c_ex, _ = exact(sets, costs, n_cond)
                ratios.append(c_gr / c_ex)
            covered = set().union(*[sets[i] for i in ch]) if ch else set()
            assert len(covered) == n_cond
        scale[str(n_cond)] = {
            "greedy_ms": float(np.mean(times)),
            "mean_ratio_to_exact": float(np.mean(ratios)) if ratios else None,
        }

    out = {"summary": summary, "scalability": scale}
    (ROOT / "results_setcover.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
