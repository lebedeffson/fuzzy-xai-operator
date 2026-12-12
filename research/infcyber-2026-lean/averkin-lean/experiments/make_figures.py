"""Рисунки для статьи (подписи на русском)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent
FIG = ROOT.parent / "figures"
FIG.mkdir(exist_ok=True)


def load(name: str) -> dict:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def fig_synthetic() -> None:
    s = load("results_synthetic.json")["triples"]
    labels = ["равенство", "положительный зазор"]
    values = [s["equality_rate"], 1 - s["equality_rate"]]

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.bar(labels, values, color=["#2a6f97", "#94a3b8"])
    ax.set_ylabel("доля случайных троек")
    ax.set_title(f"Оценка композиции: {s['n_triples']} троек, нарушений: {s['violations']}")
    for i, v in enumerate(values):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(FIG / "fig_synthetic.png", dpi=150)
    plt.close(fig)


def fig_setcover() -> None:
    data = load("results_setcover.json")["summary"]
    methods = ["greedy", "local", "full"]
    names = ["Жадная", "Локальная", "Полная"]
    share = [data["optimality_share"][m] for m in methods]
    cost = [data["normalized_cost"][m] for m in methods]
    errs = []
    for m in methods:
        lo, hi = data["normalized_cost_ci"].get(m, (0.0, 0.0))
        errs.append([data["normalized_cost"][m] - lo, hi - data["normalized_cost"][m]]
                    if m != "full" else [0, 0])
    errs = np.array(errs).T

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.6))
    a1.bar(names, share, color=["#2a6f97", "#61a5c2", "#94a3b8"])
    a1.set_ylim(0, 1.05)
    a1.set_ylabel("доля оптимальных разрезов")
    a1.set_title("(а) Оптимальность")
    for i, v in enumerate(share):
        a1.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)

    a2.bar(names, cost, yerr=errs, capsize=4, color=["#2a6f97", "#61a5c2", "#94a3b8"])
    a2.set_ylim(0, 1.1)
    a2.set_ylabel("нормированная стоимость")
    a2.set_title("(б) Стоимость (95 % ДИ)")
    for i, v in enumerate(cost):
        a2.text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_setcover.png", dpi=150)
    plt.close(fig)


def fig_wisconsin() -> None:
    d = load("results_wisconsin.json")
    names = ["Утечка\nмасштабирования", "Корректный\nконвейер"]
    vals = [d["leaky_accuracy_mean"], d["correct_accuracy_mean"]]
    errs = [d["leaky_accuracy_std"], d["correct_accuracy_std"]]

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.bar(names, vals, yerr=errs, capsize=5, color=["#c1121f", "#2a6f97"])
    ax.set_ylim(0.9, 1.0)
    ax.set_ylabel("точность (5-блочная кросс-проверка)")
    ax.set_title(f"Парная разность = {d['mean_paired_difference']:+.4f}, p = {d['paired_t_p']:.2e}")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_wisconsin.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_synthetic()
    fig_setcover()
    fig_wisconsin()
    print("figures written to", FIG)
