"""All Fig. 2 attempts so far, one small panel each: Residual RL success vs timesteps, against the paper.

Rounds a-d and the final D1 run: checkpoints every 50K re-evaluated with 100 episodes (success: dist < 1 cm,
tilt < 0.17 rad, block displacement < 15 mm). Pilots (A-D, T): training-time evaluation every 5K (20 episodes),
25K moving average. Line = mean over seeds, band = 95% CI, dotted = paper Fig. 2 Residual RL (digitized).

    python scripts/plot_history.py   -> results/fig2/history.png, results/fig2/history_summary.csv
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_fig2 import C_RES, INK, INK2, GRID, OUT, RUNS, ci95

R = "residual_r0_mu0_sig0_lam0.05"
# label, subtitle, source: ("reeval", file, group) or ("progress", run)
PANELS = [
    ("a", "1 mm gap, no bonus", ("reeval", "a", "residual_combo")),
    ("b", "2 mm gap, 15 mm threshold", ("reeval", "b", "residual_combo")),
    ("c", "+ bonus 0.5/step", ("reeval", "c", "residual_b0.5_combo")),
    ("d", "+ walls, bonus 0.5", ("reeval", "d", "residual_b0.5_combo")),
    ("d'", "+ walls, bonus 0.2", ("reeval", "d", "residual_b0.2_combo")),
    ("A1", "+ aim error e 9 mm, b 0.5", ("progress", f"{R}_fig2e_A1")),
    ("A2", "e 6 mm, b 0.5", ("progress", f"{R}_fig2e_A2")),
    ("A3", "e 9 mm, b 0.2", ("progress", f"{R}_fig2e_A3")),
    ("B1", "e 9, b 0.1", ("progress", f"{R}_fig2f_B1")),
    ("B2", "e 9, b 0", ("progress", f"{R}_fig2f_B2")),
    ("C1", "e 9, b 0.2, expl. noise 0.1", ("progress", f"{R}_fig2f_C1")),
    ("D1 pilot", "e 9, b 0.2, lr 1e-4", ("progress", f"{R}_fig2g_D1")),
    ("D1 final", "10 seeds x 500K", ("reeval", "full", "residual_D1")),
    ("T1", "D1 + end at success, b 0", ("progress", f"{R}_fig2t_T1")),
    ("T2", "D1 + end at success, b 0.5 once", ("progress", f"{R}_fig2t_T2")),
]


def load(src):
    if src[0] == "reeval":
        rows = list(csv.DictReader(open(OUT / f"reeval_summary_{src[1]}.csv")))
        pih = float(next(r for r in rows if r["group"] == "pi_H")["success_15mm"])
        d = {(int(r["seed"]), int(r["step"])): float(r["success_15mm"]) for r in rows if r["group"] == src[2]}
        seeds, steps = sorted({k[0] for k in d}), sorted({k[1] for k in d})
        a = np.array([[pih] + [d[(s, st)] for st in steps] for s in seeds])
        return np.r_[0, steps], a, pih, False
    runs = sorted((RUNS / src[1]).glob("seed*/progress.csv"))
    seqs = [[(int(r["step"]), float(r["eval_success"])) for r in csv.DictReader(open(f))] for f in runs]
    n = min(len(s) for s in seqs)
    steps = np.array([x[0] for x in seqs[0][:n]])
    return steps, np.array([[x[1] for x in s[:n]] for s in seqs]), None, True


def main():
    paper = [(int(r["step"]), float(r["residual"])) for r in csv.DictReader(open(OUT / "paper_fig2_digitized.csv"))
             if r["residual"] != ""]
    fig, axes = plt.subplots(4, 4, figsize=(14, 11.5), sharex=True, sharey=True)
    summary = []
    for ax, (lab, sub, src) in zip(axes.flat, PANELS):
        steps, a, pih, smooth = load(src)
        m, h = ci95(a)
        if smooth:
            k = 5
            m = np.convolve(np.pad(m, k // 2, mode="edge"), np.ones(k) / k, "valid")
            h = np.convolve(np.pad(h, k // 2, mode="edge"), np.ones(k) / k, "valid")
        else:
            for row in a:
                ax.plot(steps, row, color=C_RES, lw=0.6, alpha=0.25)
        ax.plot(*zip(*paper), color=INK, lw=1.4, ls=(0, (1.5, 1.5)))
        ax.fill_between(steps, np.clip(m - h, 0, 1), np.clip(m + h, 0, 1), color=C_RES, alpha=0.15, lw=0)
        ax.plot(steps, m, color=C_RES, lw=1.8, marker=None if smooth else "o", ms=3)
        if pih is not None:
            ax.axhline(pih, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.set_title(f"{lab}: {sub}\n{a.shape[0]} seeds, " + ("train eval 20 ep." if smooth else "re-eval 100 ep."),
                     fontsize=9, color=INK, loc="left")
        ax.grid(True, color=GRID, lw=0.7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        mid = np.mean((a[:, 1:] > 0.1) & (a[:, 1:] < 0.9))
        at = lambda s: float(np.interp(s, steps, a.mean(0))) if steps[-1] >= s else float("nan")
        summary.append(dict(run=lab, setting=sub, seeds=a.shape[0], last_step=int(steps[-1]),
                            s50K=round(at(50_000), 2), s100K=round(at(100_000), 2), s200K=round(at(200_000), 2),
                            s500K=round(at(500_000), 2), mid_fraction=round(mid, 2)))
    for ax in axes.flat[len(PANELS):]:
        ax.axis("off")
    ax = axes.flat[len(PANELS)]
    ax.plot([], [], color=C_RES, lw=1.8, label="ours: Residual RL, mean (95% CI)")
    ax.plot([], [], color=INK, lw=1.4, ls=(0, (1.5, 1.5)), label="paper Fig. 2 Residual RL")
    ax.plot([], [], color=INK2, lw=1, ls=(0, (4, 3)), label="π_H alone (re-eval panels)")
    ax.legend(loc="center", frameon=False, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlim(0, 500_000)
        ax.set_xticks(range(0, 500_001, 100_000))
        ax.set_xticklabels([f"{k}K" for k in range(0, 501, 100)])
    for ax in axes[:, 0]:
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("Success rate", color=INK2, fontsize=9)
    fig.suptitle("Every Fig. 2 attempt so far: Residual RL success rate vs timesteps (r = 0), against the paper",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(OUT / "history.png", dpi=150)
    with open(OUT / "history_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
