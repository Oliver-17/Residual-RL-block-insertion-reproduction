"""Fig. 2 pilots vs the paper: D1 (e = 9 mm, b = 0.2, lr 1e-4) and A3 (same, lr 3e-4).

Training-time evaluation every 5K steps (20 episodes each), 3 seeds, 200K steps. Thin lines = seeds,
bold = mean, band = 95% CI of the mean (t distribution), dotted = paper Fig. 2 Residual RL (digitized, 10 seeds).

    python scripts/plot_pilot.py   -> results/fig2/pilot_D1_A3.png
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from rrl import config

RUNS, OUT = config.ROOT / "results" / "runs", config.ROOT / "results" / "fig2"
C_OURS, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
PIH = 0.30   # pi_H alone with e = 9 mm, 200 episodes (results/_verify_e.py)


def progress(run):
    a = []
    for s in range(3):
        rows = list(csv.DictReader(open(RUNS / run / f"seed{s}" / "progress.csv")))
        steps = np.array([int(r["step"]) for r in rows])
        a.append([float(r["eval_success"]) for r in rows])
    return steps, np.array(a)


def panel(ax, run, title):
    st, a = progress(run)
    for row in a:
        ax.plot(st, row, color=C_OURS, lw=0.7, alpha=0.3)
    m = a.mean(0)
    h = stats.t.ppf(0.975, 2) * a.std(0, ddof=1) / np.sqrt(3)
    ax.fill_between(st, np.clip(m - h, 0, 1), np.clip(m + h, 0, 1), color=C_OURS, alpha=0.12, lw=0)
    ax.plot(st, m, color=C_OURS, lw=2, label="ours: mean of 3 seeds (95% CI; thin = seeds)")
    rows = list(csv.DictReader(open(OUT / "paper_fig2_digitized.csv")))
    pts = [(int(r["step"]), float(r["residual"])) for r in rows if r["residual"] != ""]
    ax.plot(*zip(*pts), color=INK, lw=2, ls=(0, (1.5, 1.5)), label="paper Fig. 2 Residual RL (digitized)")
    ax.axhline(PIH, color=INK2, lw=1.2, ls=(0, (4, 3)), label=f"π_H alone, e = 9 mm ({PIH:.0%})")
    ax.axvspan(200_000, 500_000, color="#f3f3f3", lw=0)
    ax.text(350_000, 0.05, "not run yet\n(pilot = 200K)", ha="center", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlim(0, 500_000); ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(range(0, 500_001, 100_000)); ax.set_xticklabels([f"{k}K" for k in range(0, 501, 100)])
    ax.set_xlabel("Timesteps", color=INK2)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bdbdbd")
    ax.tick_params(colors=INK2)


def main():
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    panel(axes[0], "residual_r0_mu0_sig0_lam0.05_fig2g_D1", "D1: e = 9 mm, b = 0.2, lr 1e-4")
    panel(axes[1], "residual_r0_mu0_sig0_lam0.05_fig2e_A3", "A3: e = 9 mm, b = 0.2, lr 3e-4")
    axes[0].set_ylabel("Success rate", color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, labelcolor=INK, fontsize=9)
    fig.suptitle("Fig. 2 pilots vs paper, r = 0 (training-time evaluation every 5K steps, 20 episodes each)",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "pilot_D1_A3.png", dpi=200)
    print("wrote", OUT / "pilot_D1_A3.png")


if __name__ == "__main__":
    main()
