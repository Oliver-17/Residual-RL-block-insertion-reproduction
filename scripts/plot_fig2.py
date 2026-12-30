"""Our version of the paper's Fig. 2 (left): success rate vs timesteps, Residual RL vs Only RL.

Main figure (results/fig2/fig2.png), round d, b = 0.5, success threshold 15 mm, 5 seeds:
  (a) checkpoints every 50K re-evaluated with 100 episodes each (results/fig2/reeval_summary_d.csv)
  (b) the training-time evaluation every 5K steps (20 episodes each, runs' progress.csv)
Lines are the mean over seeds, bands the 95% confidence interval of the mean (t distribution, as in the paper),
thin lines the individual seeds. pi_H alone is the dashed reference.
Appendix (results/fig2/fig2_appendix.png): b = 0.2, and the 5 mm threshold.

    python scripts/plot_fig2.py
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from rrl import config

ROOT = config.ROOT
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "fig2"
SEEDS = range(5)
C_RES, C_RL = "#257de0", "#f47230"          # categorical slots 1 and 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def ci95(a):
    """mean and half-width of the 95% CI of the mean across seeds (rows)."""
    m = a.mean(0)
    h = stats.t.ppf(0.975, a.shape[0] - 1) * a.std(0, ddof=1) / np.sqrt(a.shape[0])
    return m, h


def reeval(group, col):
    rows = list(csv.DictReader(open(OUT / "reeval_summary_d.csv")))
    pih = float(next(r for r in rows if r["group"] == "pi_H")[col])
    steps = sorted({int(r["step"]) for r in rows if r["group"] == group})
    a = np.array([[float(next(r for r in rows if r["group"] == group and int(r["seed"]) == s
                              and int(r["step"]) == st)[col]) for st in steps] for s in SEEDS])
    return np.array(steps), a, pih


def progress(run):
    out = []
    for s in SEEDS:
        rows = list(csv.DictReader(open(RUNS / run / f"seed{s}" / "progress.csv")))
        out.append([(int(r["step"]), float(r["eval_success"])) for r in rows])
    steps = np.array([x[0] for x in out[0]])
    return steps, np.array([[x[1] for x in o] for o in out])


def style(ax, title):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlim(0, 500_000)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(range(0, 500_001, 100_000))
    ax.set_xticklabels([f"{k}K" for k in range(0, 501, 100)])
    ax.set_xlabel("Timesteps", color=INK2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bdbdbd")
    ax.tick_params(colors=INK2)


def draw(ax, steps, a, color, label, start=None, seeds=True, marker="o"):
    if start is not None:                       # step 0: pi_H for residual (its policy at the start), 0 for Only RL
        steps = np.r_[0, steps]
        a = np.c_[np.full(a.shape[0], start), a]
    m, h = ci95(a)
    if seeds:
        for row in a:
            ax.plot(steps, row, color=color, lw=0.7, alpha=0.25)
    ax.fill_between(steps, np.clip(m - h, 0, 1), np.clip(m + h, 0, 1), color=color, alpha=0.15, lw=0)
    ax.plot(steps, m, color=color, lw=2, marker=marker, ms=4 if marker else 0, label=label)
    return m


def paper(ax):
    """Paper's Fig. 2 (left), digitized from the PDF (results/fig2/paper_fig2_digitized.csv): means only."""
    rows = list(csv.DictReader(open(OUT / "paper_fig2_digitized.csv")))
    for key, color, label in (("residual", C_RES, "Residual RL (paper, digitized)"),
                              ("only_rl", C_RL, "Only RL (paper, digitized)")):
        pts = [(int(r["step"]), float(r[key])) for r in rows if r[key] != ""]
        ax.plot(*zip(*pts), color=color, lw=1.6, ls=(0, (1.5, 1.5)), label=label)


def pih_line(ax, pih):
    ax.axhline(pih, color=INK2, lw=1.2, ls=(0, (4, 3)), label=f"π_H alone ({pih:.0%})")


def main():
    plt.rcParams.update({"font.size": 10, "axes.labelcolor": INK2})
    res, rl = "residual_r0_mu0_sig0_lam0.05_fig2d_b0.5_combo", "rl_r0_mu0_sig0_lam0.05_fig2d_b0.5_default"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    st, a, pih = reeval("residual_b0.5_combo", "success_15mm")
    _, b, _ = reeval("rl_b0.5_default", "success_15mm")
    style(axes[0], "(a) checkpoints every 50K, 100 episodes each")
    draw(axes[0], st, a, C_RES, "Residual RL", start=pih)
    draw(axes[0], st, b, C_RL, "Only RL", start=0.0)
    paper(axes[0])
    pih_line(axes[0], pih)
    axes[0].set_ylabel("Success rate", color=INK2)

    style(axes[1], "(b) training-time evaluation every 5K, 20 episodes each")
    s1, a1 = progress(res)
    s2, b1 = progress(rl)
    draw(axes[1], s1, a1, C_RES, "Residual RL", seeds=False, marker=None)
    draw(axes[1], s2, b1, C_RL, "Only RL", seeds=False, marker=None)
    paper(axes[1])
    pih_line(axes[1], pih)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, labelcolor=INK, fontsize=9)
    fig.suptitle("Block insertion, r = 0: success rate (mean of 5 seeds, 95% CI; thin lines = seeds)\n"
                 "ours: b = 0.5, threshold 15 mm, keep-out walls; dotted: paper Fig. 2 (10 seeds)",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig2.png", dpi=200)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    st, a, pih = reeval("residual_b0.2_combo", "success_15mm")
    _, b, _ = reeval("rl_b0.2_default", "success_15mm")
    style(axes[0], "(c) success bonus b = 0.2, threshold 15 mm")
    draw(axes[0], st, a, C_RES, "Residual RL", start=pih)
    draw(axes[0], st, b, C_RL, "Only RL", start=0.0)
    pih_line(axes[0], pih)
    axes[0].set_ylabel("Success rate", color=INK2)
    st, a, pih = reeval("residual_b0.5_combo", "success_5mm")
    _, b, _ = reeval("rl_b0.5_default", "success_5mm")
    style(axes[1], "(d) success bonus b = 0.5, threshold 5 mm")
    draw(axes[1], st, a, C_RES, "Residual RL", start=pih)
    draw(axes[1], st, b, C_RL, "Only RL", start=0.0)
    pih_line(axes[1], pih)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, labelcolor=INK)
    fig.suptitle("Appendix: sensitivity to the success bonus b and to the displacement threshold "
                 "(checkpoints every 50K, 100 episodes, 5 seeds, 95% CI)", color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig2_appendix.png", dpi=200)
    print("wrote", OUT / "fig2.png", OUT / "fig2_appendix.png")


if __name__ == "__main__":
    main()
