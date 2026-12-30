"""Fig. 3 stand-in, feasibility check (no training): pi_H success when each standing block gets its own fixed yaw (left, right).

pi_H = residual env with zero residual, Q2 config (goal error e, termination as in training). 10 "seeds" x N episodes,
episode seeds 70000 + 1000 s + i. Also records how often the blocks are already displaced / fallen right after reset.

    python scripts/check_fig3.py [--n 100]   -> results/fig3/check_pih_indep.csv
"""
import argparse, csv, json
from multiprocessing import Pool
import numpy as np
from rrl import config
from rrl.envs import make_env

Q2 = config.ROOT / "results" / "runs" / "residual_r0_mu0_sig0_lam0.05_fig2q_Q2" / "seed0" / "config.json"
DEGS = [(l, r) for l in (-20, 0, 20) for r in (-20, 0, 20)] + [(l, r) for l in (-10, 0, 10) for r in (-10, 0, 10) if (l, r) != (0, 0)] + [(l, r) for l in (-5, 0, 5) for r in (-5, 0, 5) if (l, r) != (0, 0)]


def job(j):
    deg, seed, n = j
    cfg = json.loads(Q2.read_text())["cfg"]
    env = make_env(0.0, 0.0, 0.0, residual=True, cfg=cfg)
    succ, fallen, moved = [], [], []
    for i in range(n):
        env.reset(seed=70_000 + 1000 * seed + i, options={"yaw": np.deg2rad(deg)})
        done = False
        while not done:
            _, _, term, trunc, info = env.step(np.zeros(3, dtype=np.float32))
            done = term or trunc
        succ.append(float(info["is_success"]))
        p = env.unwrapped.p
        fallen.append(float(max(abs(info["tilt_left"]), abs(info["tilt_right"])) >= p["success_tilt"]))
        moved.append(float(max(info["disp_left"], info["disp_right"]) >= p["success_disp"]))
    return dict(deg_l=deg[0], deg_r=deg[1], seed=seed, success=np.mean(succ), fallen=np.mean(fallen), moved=np.mean(moved))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); a = ap.parse_args()
    with Pool(28) as p:
        rows = p.map(job, [(d, s, a.n) for d in DEGS for s in range(10)])
    out = config.ROOT / "results" / "fig3" / "check_pih_indep.csv"; out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for d in DEGS:
        r = [x for x in rows if (x["deg_l"], x["deg_r"]) == d]
        s = np.array([x["success"] for x in r])
        print(f"L{d[0]:+4d} R{d[1]:+4d} deg  success {100*s.mean():5.1f}% (seed range {100*s.min():.0f}-{100*s.max():.0f})"
              f"  fallen {100*np.mean([x['fallen'] for x in r]):5.1f}%  moved {100*np.mean([x['moved'] for x in r]):5.1f}%")
