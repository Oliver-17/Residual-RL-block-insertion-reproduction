"""Draw every figure of the reproduction (Fig. 2, Fig. 3 a/b/c, Fig. 4 a/b/c, pi_H vs RL share), one PNG each.

Reads only results that are in the repository (progress.csv of the Fig. 2 / Fig. 3 runs, the evaluation
csv files and the json made from them), so it runs without training anything:

    ./docker/run.sh python scripts/make_figs.py            # -> results/figs/*.png

Mean of 10 seeds, band = 95% confidence interval over seeds.
"""
import csv, glob, json, os
from collections import defaultdict

import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

R = "results"
OUT = f"{R}/figs"
os.makedirs(OUT, exist_ok=True)
C = {"q2": "#1f6fb4", "q3": "#2a9d5c", "pih": "#6b6b6b", "rl": "#c0504d", "paper": "#e08a00"}
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e8e8e8", "axes.edgecolor": "#444444", "lines.linewidth": 1.8, "savefig.dpi": 200,
    "legend.frameon": False, "legend.fontsize": 9})


def pct(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); ax.set_ylim(-0.02, 1.03)


def band(ax, x, m, lo, hi, color, label, ls="-", clip=True):
    if clip: lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
    ax.fill_between(x, lo, hi, color=color, alpha=0.14, lw=0)
    return ax.plot(x, m, color=color, ls=ls, label=label)[0]


def ci(v):
    v = np.asarray(v, float); m = v.mean(); se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
    return m, m - 1.96 * se, m + 1.96 * se


def smooth(v, w=5):
    v = np.asarray(v, float); k = np.ones(w) / w
    return np.convolve(np.pad(v, (w // 2, w // 2), mode="edge"), k, "valid")


def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png"); plt.close(fig); print("wrote", f"{OUT}/{name}.png")


# ---------------------------------------------------------------- Fig. 2: success vs training steps, r = 0
def train_curve(tag):
    seeds = []
    for f in sorted(glob.glob(f"{R}/runs/*_{tag}/seed*/progress.csv")):
        rows = list(csv.DictReader(open(f)))
        seeds.append(([int(r["step"]) for r in rows], [float(r["eval_success"]) for r in rows]))
    n = min(len(s[0]) for s in seeds)
    a = np.array([smooth(s[1][:n]) for s in seeds])
    m = a.mean(0); se = a.std(0, ddof=1) / np.sqrt(len(a))
    return np.array(seeds[0][0][:n]) / 1e3, m, m - 1.96 * se, m + 1.96 * se


fig, ax = plt.subplots(figsize=(7, 4.6))
band(ax, *train_curve("fig2q_Q2"), C["q2"], "Q2 Residual RL")
band(ax, *train_curve("fig2q_Q3"), C["q3"], "Q3 Residual RL")
x, m, lo, hi = train_curve("fig2q_Q2rl"); ax.plot(x, m, color=C["rl"], label="Only RL")
pih = float([r for r in csv.DictReader(open(f"{R}/fig2/reeval_summary_q10.csv")) if r["group"] == "pi_H"][0]["success_15mm"])
ax.axhline(pih, color=C["pih"], ls="--", lw=1.4, label=f"$\\pi_H$ only ({pih:.0%})")
p = list(csv.DictReader(open(f"{R}/fig2/paper_fig2_digitized.csv")))
ps = np.array([float(q["step"]) for q in p]) / 1e3
for col, ls, lab in [("residual", ":", "Paper: Residual RL"), ("only_rl", "-.", "Paper: Only RL")]:
    v = np.array([float(q[col]) if q[col] else np.nan for q in p]); mk = ~np.isnan(v)
    ax.plot(ps[mk], v[mk], color=C["paper"], ls=ls, label=lab)
pct(ax); ax.set_xlim(0, 500); ax.set_xlabel("Training steps (K)"); ax.set_ylabel("Success rate")
ax.set_title("Fig. 2  Residual RL vs Only RL (r = 0)")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
save(fig, "fig2")

# ---------------------------------------------------------------- Fig. 3
d3 = json.load(open(f"{R}/fig3/fig3.json"))


def noyes(path, method):
    """per seed: success with both blocks straight ('no') and mean of the 8 rotated combos ('yes'),
    averaged over the 200K / 250K / 300K checkpoints (pi_H: step 0)."""
    per = defaultdict(lambda: {"no": [], "yes": []})
    for r in csv.DictReader(open(path)):
        if r["method"] != method: continue
        k = "no" if (float(r["deg_l"]), float(r["deg_r"])) == (0, 0) else "yes"
        per[r["seed"]][k].append(float(r["success"]))
    return {k: ci([np.mean(v[k]) for v in per.values()]) for k in ("no", "yes")}


fig, ax = plt.subplots(figsize=(5.5, 4))
groups = [("$\\pi_H$", noyes(f"{R}/fig3/eval.csv", "pi_H"), C["pih"]),
          ("Q2 Residual", noyes(f"{R}/fig3/eval.csv", "residual"), C["q2"]),
          ("Q3 Residual", noyes(f"{R}/fig3/eval_fig3q3.csv", "residual"), C["q3"])]
for i, (lab, d, col) in enumerate(groups):
    for j, k in enumerate(("no", "yes")):
        m, lo, hi = d[k]; xx = j + (i - 1) * 0.26
        ax.bar(xx, m, 0.24, color=col, label=lab if j == 0 else None)
        ax.errorbar(xx, m, [[m - max(lo, 0)], [hi - m]], color="#333333", capsize=3, lw=1)
        ax.text(xx, hi + 0.02, f"{m:.0%}", ha="center", fontsize=8.5)
ax.set_xticks([0, 1], ["No rotation", "Rotated (0 / ±20°)"]); pct(ax); ax.set_ylabel("Success rate")
ax.set_title("Fig. 3(a)  success, blocks straight vs rotated"); ax.legend(loc="upper right")
save(fig, "fig3a")

fig, ax = plt.subplots(figsize=(6, 4))
x = np.array(d3["b"]["steps"]) / 1e3
for key, col, lab in [("success", "q2", "Q2 Residual RL"), ("q3_success", "q3", "Q3 Residual RL")]:
    a = np.array(d3["b"][key], float)
    band(ax, x, smooth(a[:, 0]), smooth(a[:, 1]), smooth(a[:, 2]), C[col], lab)
ax.axhline(groups[0][1]["yes"][0], color=C["pih"], ls="--", lw=1.4, label="$\\pi_H$ only (rotated)")
pct(ax); ax.set_xlim(0, 300); ax.set_xlabel("Training steps (K)"); ax.set_ylabel("Success rate")
ax.set_title("Fig. 3(b)  learning curve, blocks rotated 0 / ±20°"); ax.legend(loc="upper left")
save(fig, "fig3b")

mus = ["0", "0.05", "0.1", "0.15", "0.2"]
blues = ["#08306b", "#2166ac", "#4393c3", "#7fb2d9", "#b5d3ec"]
greens = ["#00441b", "#1b7837", "#3fae6a", "#7fcf98", "#b7e4c4"]
for key, name, ramp in [("c", "Q2", blues), ("c_q3", "Q3", greens)]:
    fig, ax = plt.subplots(figsize=(6, 4))
    for mu, cc in zip(mus, ramp):
        dd = d3[key][mu]; xs = np.array(dd["steps"]) / 1e3
        ax.plot(xs, smooth(np.array(dd["success"], float)[:, 0]), color=cc, label=f"μ = {mu}")
    pct(ax); ax.set_xlim(0, 300); ax.set_xlabel("Training steps (K)"); ax.set_ylabel("Success rate")
    ax.set_title(f"Fig. 3(c)  control bias μ, {name} Residual RL"); ax.legend(ncol=2, loc="lower right")
    save(fig, f"fig3c_{name}")

def term_return_rows(R="results"):
    """Average return as evaluated during the Fig. 4 evaluation (episodes end on success, like training),
    every episode counted. Q3's one-time success bonus (+0.5 per success) is taken out so that Q2, Q3 and pi_H
    are scored by the same reward: return without bonus = return_mean - 0.5 * success (exact, it is paid once)."""
    rows = []
    for f, mp in ((f"{R}/fig4/eval.csv", {"pi_H": "pi_H", "residual": "Q2"}), (f"{R}/fig4/eval_fig4q3.csv", {"residual": "Q3"})):
        for r in csv.DictReader(open(f)):
            if r["method"] not in mp: continue
            m = mp[r["method"]]
            ret = float(r["return_mean"]) - (0.5 * float(r["success"]) if m == "Q3" else 0.0)
            rows.append({"panel": r["panel"], "rot": r["rot"], "mu": r["mu"], "sigma": r["sigma"], "method": m,
                         "seed": r["seed"], "retenv": ret})
    return rows

# ---------------------------------------------------------------- Fig. 4: success and average return (episodes end on success, Q3 without its bonus)
d4 = json.load(open(f"{R}/fig4/fig4.json"))
E = term_return_rows(R)
xkey = {"a": "rot", "b": "sigma", "c": "mu"}
xl = {"a": "Rotation range r (rad)", "b": "Control noise σ", "c": "Control bias μ (σ = 0.05)"}
tt = {"a": "(a) block rotation", "b": "(b) control noise", "c": "(c) control bias"}
for k in "abc":
    fig, ax = plt.subplots(figsize=(5.5, 4))
    x = np.array(d4[k]["x"])
    for key, col, lab, ls in [("residual", "q2", "Q2 Residual", "-"), ("residual_q3", "q3", "Q3 Residual", "-"),
                              ("pi_H", "pih", "$\\pi_H$ only", "--")]:
        a = np.array(d4[k][f"avg3|{key}|success"])
        band(ax, x, a[:, 0], a[:, 1], a[:, 2], C[col], lab, ls=ls); ax.plot(x, a[:, 0], "o", color=C[col], ms=4)
    pct(ax); ax.set_xlabel(xl[k]); ax.set_ylabel("Success rate"); ax.set_title(f"Fig. 4{tt[k]}: success"); ax.legend()
    save(fig, f"fig4{k}_success")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    rows = [r for r in E if r["panel"] == k]
    xs = sorted({float(r[xkey[k]]) for r in rows})
    for meth, col, lab, ls in [("Q2", "q2", "Q2 Residual", "-"), ("Q3", "q3", "Q3 Residual", "-"), ("pi_H", "pih", "$\\pi_H$ only", "--")]:
        st = []
        for xv in xs:
            per = defaultdict(list)
            for r in rows:
                if r["method"] == meth and float(r[xkey[k]]) == xv: per[r["seed"]].append(float(r["retenv"]))
            st.append(ci([np.mean(v) for v in per.values()]))
        st = np.array(st)
        band(ax, xs, st[:, 0], st[:, 1], st[:, 2], C[col], lab, ls=ls, clip=False); ax.plot(xs, st[:, 0], "o", color=C[col], ms=4)
    ax.set_xlabel(xl[k]); ax.set_ylabel("Average return (all episodes)"); ax.set_title(f"Fig. 4{tt[k]}: return"); ax.legend()
    save(fig, f"fig4{k}_return")

# ---------------------------------------------------------------- pi_H vs RL share along the task (results/share/steps.csv)
S = list(csv.DictReader(open(f"{R}/share/steps.csv")))
edges = np.arange(-1, 17, 1.0)


def mag(b_, part, who):
    f = lambda key: np.array([float(r[key]) for r in b_])
    x, y, z = f(f"{who}x"), f(f"{who}y"), f(f"{who}z")
    return {"all": np.sqrt(x**2 + y**2 + z**2), "xy": np.hypot(x, y), "z": np.abs(z)}[part].mean()


for name, col in (("Q2", C["q2"]), ("Q3", C["q3"])):
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (part, title) in zip(axs, (("all", "(a) whole motion"), ("xy", "(b) horizontal (x, y)"), ("z", "(c) vertical (z)"))):
        st = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            vals = []
            for seed in range(10):
                b_ = [r for r in S if r["cfg"] == name and int(r["seed"]) == seed and lo <= float(r["dz"]) * 100 < hi]
                if len(b_) < 5: continue
                pb, rb = mag(b_, part, "b"), mag(b_, part, "r"); vals.append(rb / (pb + rb))
            if len(vals) >= 3: st.append(((lo + hi) / 2, *ci(vals)))
        st = np.array(st)
        band(ax, st[:, 0], 1 - st[:, 1], 1 - st[:, 3], 1 - st[:, 2], C["pih"], "$\\pi_H$ (P controller)", ls="--")
        band(ax, st[:, 0], st[:, 1], st[:, 2], st[:, 3], col, f"RL residual ({name})")
        ax.axvline(11, color="#999999", lw=1, ls=":"); ax.set_xlim(16, -0.5); ax.set_title(title); pct(ax)
        ax.set_xlabel("Held block above its goal (cm)")
    axs[0].set_ylabel("Share of the motion"); axs[0].legend(loc="center left")
    fig.suptitle(f"{name}: share of pi_H and RL in the executed motion (start → goal)")
    save(fig, f"share_{name}")
