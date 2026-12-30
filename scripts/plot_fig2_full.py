"""Official Fig. 2 (left), r = 0: Residual RL (D1) vs Only RL, 10 seeds x 500K, vs the paper.

  (a) checkpoints every 50K re-evaluated with 100 episodes each (results/fig2/reeval_summary_full.csv)
  (b) training-time evaluation every 5K (20 episodes each); faint = mean of seeds, bold = 25K moving average
Bands = 95% CI of the mean over seeds (t distribution); thin lines in (a) = seeds; dotted = paper (digitized).
D1: pi_H goal error e = 9 mm, success bonus b = 0.2, keep-out walls, TD3 lr 1e-4, expl 0.03, target noise 0.05,
actor_reg 0.1 (Only RL: same but actor_reg 0).

    python scripts/plot_fig2_full.py  -> results/fig2/fig2_full.png
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_fig2 import C_RES, C_RL, INK, INK2, OUT, RUNS, ci95, draw, paper, pih_line, style

SEEDS = range(10)
RES, RL = "residual_r0_mu0_sig0_lam0.05_fig2full_D1", "rl_r0_mu0_sig0_lam0.05_fig2full_D1noreg"


def reeval(group, col="success_15mm"):
    rows = list(csv.DictReader(open(OUT / "reeval_summary_full.csv")))
    pih = float(next(r for r in rows if r["group"] == "pi_H")[col])
    d = {(r["group"], int(r["seed"]), int(r["step"])): float(r[col]) for r in rows}
    steps = sorted({k[2] for k in d if k[0] == group})
    return np.array(steps), np.array([[d[(group, s, st)] for st in steps] for s in SEEDS]), pih


def progress(run):
    a = []
    for s in SEEDS:
        rows = list(csv.DictReader(open(RUNS / run / f"seed{s}" / "progress.csv")))
        steps = np.array([int(r["step"]) for r in rows])
        a.append([float(r["eval_success"]) for r in rows])
    return steps, np.array(a)


def smooth(steps, a, color, label, k=5):
    m, h = ci95(a)
    ker = np.ones(k) / k
    ms = np.convolve(np.pad(m, k // 2, mode="edge"), ker, "valid")
    hs = np.convolve(np.pad(h, k // 2, mode="edge"), ker, "valid")
    ax = plt.gca()
    ax.plot(steps, m, color=color, lw=0.8, alpha=0.35)
    ax.fill_between(steps, np.clip(ms - hs, 0, 1), np.clip(ms + hs, 0, 1), color=color, alpha=0.15, lw=0)
    ax.plot(steps, ms, color=color, lw=2, label=label)


def main():
    plt.rcParams.update({"font.size": 10, "axes.labelcolor": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    st, a, pih = reeval("residual_D1")
    _, b, _ = reeval("rl_D1noreg")
    style(axes[0], "(a) checkpoints every 50K, 100 episodes each")
    draw(axes[0], st, a, C_RES, "Residual RL", start=pih)
    draw(axes[0], st, b, C_RL, "Only RL", start=0.0)
    paper(axes[0])
    pih_line(axes[0], pih)
    axes[0].set_ylabel("Success rate", color=INK2)

    plt.sca(axes[1])
    style(axes[1], "(b) training-time eval every 5K (20 ep.), 25K moving avg.")
    smooth(*progress(RES), C_RES, "Residual RL")
    smooth(*progress(RL), C_RL, "Only RL")
    paper(axes[1])
    pih_line(axes[1], pih)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, labelcolor=INK, fontsize=9)
    fig.suptitle("Block insertion, r = 0: success rate (mean of 10 seeds, 95% CI; thin lines = seeds)\n"
                 "ours: D1 (π_H aim error 9 mm, bonus 0.2, walls, lr 1e-4), threshold 15 mm; "
                 "dotted: paper Fig. 2 (10 seeds)", color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig2_full.png", dpi=200)
    print("wrote", OUT / "fig2_full.png")


if __name__ == "__main__":
    main()
