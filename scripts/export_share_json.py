"""Export pi_H vs RL share per height bin (same method as make_docx_figs.py) to JSON for the web page."""
import csv, json, sys
import numpy as np
S = list(csv.DictReader(open("results/share/steps.csv")))
edges = np.arange(-1, 17, 1.0)
def mag(b_, part, who):
    f = lambda k: np.array([float(r[k]) for r in b_])
    x, y, z = (f(f"{who}x"), f(f"{who}y"), f(f"{who}z"))
    return {"all": np.sqrt(x**2 + y**2 + z**2), "xy": np.hypot(x, y), "z": np.abs(z)}[part].mean()
out = {}
for name in ("Q2", "Q3"):
    for part in ("all", "xy", "z"):
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            vals, pm, rm = [], [], []
            for seed in range(10):
                b_ = [r for r in S if r["cfg"] == name and int(r["seed"]) == seed and lo <= float(r["dz"]) * 100 < hi]
                if len(b_) < 5: continue
                pb, rb = mag(b_, part, "b"), mag(b_, part, "r")
                vals.append(rb / (pb + rb)); pm.append(pb * 1000); rm.append(rb * 1000)
            if len(vals) < 3: continue
            v = np.array(vals); se = v.std(ddof=1) / np.sqrt(len(v))
            rows.append([(lo + hi) / 2, round(v.mean(), 4), round(max(0, v.mean() - 1.96 * se), 4),
                         round(min(1, v.mean() + 1.96 * se), 4), round(np.mean(pm), 2), round(np.mean(rm), 2), len(vals)])
        out[f"{name}|{part}"] = rows
json.dump(out, open(sys.argv[1], "w"), separators=(",", ":"))
print("ok", {k: len(v) for k, v in out.items()})
