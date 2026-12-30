"""Fig. 4 data for the web page: results/fig4/eval.csv (Q2) [+ eval_fig4q3.csv (Q3)] -> results/fig4/fig4.json.
Q3 keys use the method name "residual_q3" (pi_H is taken from the Q2 file).
For each panel / setting / method: mean and 95% CI over the 10 seeds of return and success.
'last' = the 300K checkpoint alone, 'avg3' = per seed the mean of the 200K, 250K, 300K checkpoints."""
import csv, json
from pathlib import Path
import numpy as np
from scipy import stats
OUT = Path(__file__).resolve().parents[1] / "results" / "fig4"
rows = list(csv.DictReader(open(OUT / "eval.csv")))
if (OUT / "eval_fig4q3.csv").exists():
    for r in csv.DictReader(open(OUT / "eval_fig4q3.csv")):
        if r["method"] == "residual":
            rows.append({**r, "method": "residual_q3"})
X = {"a": "rot", "b": "sigma", "c": "mu"}

def ci(v):
    v = np.asarray(v); m = v.mean()
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return [round(float(m), 4), round(float(m - h), 4), round(float(m + h), 4)]

out = {}
for p, key in X.items():
    xs = sorted({float(r[key]) for r in rows if r["panel"] == p})
    out[p] = {"x": xs}
    for mode in ("last", "avg3"):
        for method in ("pi_H", "residual", "residual_q3"):
            for metric in ("return_mean", "success"):
                series = []
                for x in xs:
                    rs = [r for r in rows if r["panel"] == p and float(r[key]) == x and r["method"] == method]
                    if not rs:
                        break
                    per = {}
                    for r in rs:
                        if method != "pi_H" and mode == "last" and int(r["step"]) != 300000:
                            continue
                        per.setdefault(r["seed"], []).append(float(r[metric]))
                    series.append(ci([np.mean(v) for v in per.values()]))
                if len(series) == len(xs):
                    out[p][f"{mode}|{method}|{metric}"] = series
(OUT / "fig4.json").write_text(json.dumps(out))
for p in X:
    print(p, "x", out[p]["x"])
    for k in ("avg3|pi_H|success", "avg3|residual|success", "avg3|residual_q3|success", "avg3|pi_H|return_mean", "avg3|residual|return_mean"):
        if k in out[p]:
            print("  ", k, [s[0] for s in out[p][k]])
