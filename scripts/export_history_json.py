"""Export every Fig. 2 attempt as JSON for the summary web page: results/fig2/history.json.
Re-evaluated runs: mean / 95% CI over seeds at 50K checkpoints (100 episodes, 15 mm threshold).
Pilots: training-time eval every 5K (20 episodes), 25K moving average of the seed mean and CI.
"""
import csv, json
import numpy as np
from scipy import stats
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results/fig2"; RUNS = ROOT / "results/runs"
R = "residual_r0_mu0_sig0_lam0.05"
SRC = {"a": ("reeval", "a", "residual_combo"), "b": ("reeval", "b", "residual_combo"),
       "c": ("reeval", "c", "residual_b0.5_combo"), "d": ("reeval", "d", "residual_b0.5_combo"),
       "d2": ("reeval", "d", "residual_b0.2_combo"),
       "A1": ("progress", f"{R}_fig2e_A1"), "A2": ("progress", f"{R}_fig2e_A2"), "A3": ("progress", f"{R}_fig2e_A3"),
       "B1": ("progress", f"{R}_fig2f_B1"), "B2": ("progress", f"{R}_fig2f_B2"), "C1": ("progress", f"{R}_fig2f_C1"),
       "D1p": ("progress", f"{R}_fig2g_D1"), "D1": ("reeval", "full", "residual_D1"),
       "D1rl": ("reeval", "full", "rl_D1noreg"),
       "T1": ("reeval", "t", "residual_T1"), "T2": ("reeval", "t", "residual_T2"),
       **{q: ("reeval", "q", f"residual_{q}") for q in ("Q1", "Q4")},
       "Q2": ("reeval", "q10", "residual_Q2"), "Q3": ("reeval", "q10", "residual_Q3"),
       "Q2rl": ("reeval", "q10", "rl_Q2rl"), "Q3rl": ("reeval", "q10", "rl_Q3rl"),
       "R2": ("reeval", "r", "residual_R2"),
       "N0": ("reeval", "n", "residual_N0"), "N1": ("reeval", "n", "residual_N1")}

def ci(a):
    m = a.mean(0)
    h = stats.t.ppf(0.975, a.shape[0] - 1) * a.std(0, ddof=1) / np.sqrt(a.shape[0])
    return m, h

def load(src):
    if src[0] == "reeval":
        rows = list(csv.DictReader(open(OUT / f"reeval_summary_{src[1]}.csv")))
        pih = float(next(r for r in rows if r["group"] == "pi_H")["success_15mm"])
        d = {(int(r["seed"]), int(r["step"])): float(r["success_15mm"]) for r in rows if r["group"] == src[2]}
        seeds, steps = sorted({k[0] for k in d}), sorted({k[1] for k in d})
        start = 0.0 if src[2].startswith("rl") else pih
        a = np.array([[start] + [d[(s, st)] for st in steps] for s in seeds])
        m, h = ci(a)
        return dict(kind="reeval", pih=pih, seeds=len(seeds), x=[0] + steps, m=m.round(3).tolist(),
                    lo=np.clip(m - h, 0, 1).round(3).tolist(), hi=np.clip(m + h, 0, 1).round(3).tolist(),
                    each=a.round(2).tolist())
    seqs = [[(int(r["step"]), float(r["eval_success"])) for r in csv.DictReader(open(f))]
            for f in sorted((RUNS / src[1]).glob("seed*/progress.csv"))]
    n = min(len(s) for s in seqs)
    a = np.array([[x[1] for x in s[:n]] for s in seqs]); x = [p[0] for p in seqs[0][:n]]
    m, h = ci(a); k = 5
    sm = lambda v: np.convolve(np.pad(v, k // 2, mode="edge"), np.ones(k) / k, "valid")
    m, h = sm(m), sm(h)
    return dict(kind="progress", seeds=len(seqs), x=x, m=m.round(3).tolist(),
                lo=np.clip(m - h, 0, 1).round(3).tolist(), hi=np.clip(m + h, 0, 1).round(3).tolist())

paper = [(int(r["step"]), float(r["residual"]) if r["residual"] else float("nan"), r["only_rl"]) for r in csv.DictReader(open(OUT / "paper_fig2_digitized.csv"))]
out = {"paper": [[s, v] for s, v, _ in paper if v == v],
       "paper_rl": [[s, float(o)] for s, _, o in paper if o != ""],
       "runs": {k: load(v) for k, v in SRC.items()}}
(OUT / "history.json").write_text(json.dumps(out))
print({k: (v["seeds"], v["x"][-1]) for k, v in out["runs"].items()})
