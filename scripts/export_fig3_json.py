"""Fig. 3 stand-in -> results/fig3/fig3.json for the results page.

(c): learning curves of the Fig. 4(c) runs (Q2 config, sigma = 0.05, mu = 0..0.2, 10 seeds), from the in-training
evaluation in progress.csv (20 episodes every 5K steps). Mean over seeds and 95% t-CI, also a 3-point moving average.
pi_H level per mu from results/fig4/eval.csv. Feasibility check (pi_H at fixed yaw) from results/fig3/check_pih.csv.
"""
import csv, json
from collections import defaultdict
import numpy as np
from scipy import stats
from rrl import config

R = config.ROOT / "results"
MUS = (0, 0.05, 0.1, 0.15, 0.2)


def ci(a):
    a = np.asarray(a, float); m = a.mean()
    h = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0
    return [round(m, 4), round(m - h, 4), round(m + h, 4)]


def smooth(a, k=3):
    a = np.asarray(a, float); out = np.copy(a)
    for i in range(len(a)):
        out[i] = a[max(0, i - k + 1):i + 1].mean()
    return out


out = {"c": {}}
for mu in MUS:
    d = R / "runs" / f"residual_r0_mu{mu:g}_sig0.05_lam0.05_fig4"
    per = {"success": [], "return": []}
    steps = None
    for s in range(10):
        rows = list(csv.DictReader(open(d / f"seed{s}" / "progress.csv")))
        steps = [int(r["step"]) for r in rows]
        per["success"].append([float(r["eval_success"]) for r in rows])
        per["return"].append([float(r["eval_return"]) for r in rows])
    e = {"steps": steps}
    for k, v in per.items():
        v = np.array(v)
        e[k] = [ci(v[:, i]) for i in range(v.shape[1])]
        sm = np.array([smooth(x) for x in v])
        e[k + "_sm"] = [ci(sm[:, i]) for i in range(sm.shape[1])]
    out["c"][f"{mu:g}"] = e

pih = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(R / "fig4" / "eval.csv")):
    if r["panel"] == "c" and r["method"] == "pi_H":
        pih[float(r["mu"])]["success"].append(float(r["success"]))
        pih[float(r["mu"])]["return"].append(float(r["return_mean"]))
out["pih_c"] = {f"{mu:g}": {k: ci(v) for k, v in pih[mu].items()} for mu in MUS}

chk = defaultdict(list)
for r in csv.DictReader(open(R / "fig3" / "check_pih.csv")):
    chk[int(r["deg"])].append(float(r["success"]))
out["check"] = {str(k): ci(v) for k, v in sorted(chk.items())}
(R / "fig3" / "fig3.json").write_text(json.dumps(out))
for mu in MUS:
    e = out["c"][f"{mu:g}"]
    print(mu, "success at 50K/100K/200K/300K (smoothed):", [round(e["success_sm"][e["steps"].index(t)][0] * 100) for t in (50000, 100000, 200000, 300000)],
          " pi_H", round(out["pih_c"][f"{mu:g}"]["success"][0] * 100))

# ---- (a)(b): the Fig. 3 runs (each block independently 0 / +-20 deg)
D3 = R / "runs" / "residual_r0_mu0_sig0_lam0.05_fig3"
if (R / "fig3" / "eval.csv").exists():
    ev = list(csv.DictReader(open(R / "fig3" / "eval.csv")))
    combos = [(l, r) for l in (-20, 0, 20) for r in (-20, 0, 20)]
    a = {}
    for c in combos:
        e = {}
        for m in ("pi_H", "residual"):
            per = defaultdict(list)
            for x in ev:
                if (int(x["deg_l"]), int(x["deg_r"])) == c and x["method"] == m:
                    per[int(x["seed"])].append(float(x["success"]))
            e[m] = ci([np.mean(v) for v in per.values()])
        a[f"{c[0]},{c[1]}"] = e
    seeds = {}
    for s in range(10):
        xs = [x for x in ev if x["method"] == "residual" and int(x["seed"]) == s]
        st = [float(x["success"]) for x in xs if x["deg_l"] == "0" and x["deg_r"] == "0"]
        tl = [float(x["success"]) for x in xs if not (x["deg_l"] == "0" and x["deg_r"] == "0")]
        seeds[s] = dict(all=float(np.mean([float(x["success"]) for x in xs])), straight=float(np.mean(st)),
                        tilted=float(np.mean(tl)), disp=float(np.mean([float(x["disp_mean_mm"]) for x in xs])))
    mean = {m: ci([np.mean([float(x["success"]) for x in ev if x["method"] == m and int(x["seed"]) == s]) for s in range(10)])
            for m in ("pi_H", "residual")}
    out["a"] = dict(combos=a, seeds=seeds, mean=mean)
    curves = {"success": [], "return": []}
    for s in range(10):
        rows = list(csv.DictReader(open(D3 / f"seed{s}" / "progress.csv")))
        steps = [int(r["step"]) for r in rows]
        curves["success"].append(smooth([float(r["eval_success"]) for r in rows]))
        curves["return"].append(smooth([float(r["eval_return"]) for r in rows]))
    out["b"] = {"steps": steps, **{k: [ci(np.array(v)[:, i]) for i in range(len(steps))] for k, v in curves.items()},
                "seeds_success": [[round(float(x), 3) for x in v] for v in curves["success"]]}
    (R / "fig3" / "fig3.json").write_text(json.dumps(out))
    print("(a)(b) added; residual mean", mean["residual"], "pi_H", mean["pi_H"])

# ---- paper-style (a): straight ("No") vs any tilted combo ("Yes"), per config, per checkpoint; plus Q3 curves
def noyes(path):
    ev = list(csv.DictReader(open(path)))
    res = {}
    for st in ("200000", "250000", "300000"):
        per = {}
        for s in range(10):
            xs = [x for x in ev if x["method"] == "residual" and x["step"] == st and int(x["seed"]) == s]
            per[s] = dict(no=float(np.mean([float(x["success"]) for x in xs if x["deg_l"] == "0" and x["deg_r"] == "0"])),
                          yes=float(np.mean([float(x["success"]) for x in xs if not (x["deg_l"] == "0" and x["deg_r"] == "0")])))
        res[st] = dict(seeds=per, no=ci([v["no"] for v in per.values()]), yes=ci([v["yes"] for v in per.values()]))
    ph = [x for x in ev if x["method"] == "pi_H"]
    res["pi_H"] = dict(no=float(np.mean([float(x["success"]) for x in ph if x["deg_l"] == "0" and x["deg_r"] == "0"])),
                       yes=float(np.mean([float(x["success"]) for x in ph if not (x["deg_l"] == "0" and x["deg_r"] == "0")])))
    return res

if (R / "fig3" / "eval_fig3q3.csv").exists():
    out["noyes"] = {"Q2": noyes(R / "fig3" / "eval.csv"), "Q3": noyes(R / "fig3" / "eval_fig3q3.csv")}
    cur = []
    for s in range(10):
        rows = list(csv.DictReader(open(R / "runs" / "residual_r0_mu0_sig0_lam0.05_fig3q3" / f"seed{s}" / "progress.csv")))
        cur.append(smooth([float(r["eval_success"]) for r in rows]))
    out["b"]["q3_success"] = [ci(np.array(cur)[:, i]) for i in range(len(out["b"]["steps"]))]
    (R / "fig3" / "fig3.json").write_text(json.dumps(out))
    print("noyes 300K:", {k: (v["300000"]["no"][0], v["300000"]["yes"][0]) for k, v in out["noyes"].items()})

# ---- (c) Q3 version: learning curves of the Fig. 4(c) Q3 runs (tag _fig4q3)
if all((R / "runs" / f"residual_r0_mu{mu:g}_sig0.05_lam0.05_fig4q3" / "seed9" / "progress.csv").exists() for mu in MUS):
    out["c_q3"] = {}
    for mu in MUS:
        d = R / "runs" / f"residual_r0_mu{mu:g}_sig0.05_lam0.05_fig4q3"
        sm, raw = [], []
        for s in range(10):
            rows = list(csv.DictReader(open(d / f"seed{s}" / "progress.csv")))
            steps = [int(r["step"]) for r in rows]
            raw.append([float(r["eval_success"]) for r in rows])
            sm.append(smooth(raw[-1]))
        out["c_q3"][f"{mu:g}"] = {"steps": steps, "success": [ci(np.array(raw)[:, i]) for i in range(len(steps))],
                                  "success_sm": [ci(np.array(sm)[:, i]) for i in range(len(steps))]}
    (R / "fig3" / "fig3.json").write_text(json.dumps(out))
    for mu in MUS:
        e = out["c_q3"][f"{mu:g}"]
        print("Q3 c", mu, [round(e["success_sm"][e["steps"].index(t)][0] * 100) for t in (50000, 100000, 200000, 300000)])
