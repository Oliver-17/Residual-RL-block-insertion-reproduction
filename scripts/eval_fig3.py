"""Fig. 3 sim stand-in (a): success of Residual RL (Fig. 3 runs: Q2 config, each block independently 0 / +-20 deg)
and pi_H for each of the 9 (left, right) yaw combinations.

Residual: checkpoints at 200K / 250K / 300K of each of the 10 seeds; pi_H: residual env with zero residual.
Episodes 80000 + 1000 s + i, i < N, yaw fixed via reset options.

    python scripts/eval_fig3.py [--n 50]   -> results/fig3/eval.csv
"""
import argparse, csv, json
from multiprocessing import Pool
import numpy as np
import torch
torch.set_num_threads(1)
from rrl import config
from rrl.algos import TD3
from rrl.envs import make_env

RUNS = config.ROOT / "results" / "runs"
D = None
COMBOS = [(l, r) for l in (-20, 0, 20) for r in (-20, 0, 20)]
STEPS = (200_000, 250_000, 300_000)


def job(j):
    (dl, dr), method, seed, step, n, tag = j
    D = RUNS / f"residual_r0_mu0_sig0_lam0.05{tag}"
    cfg = json.loads((D / f"seed{seed}" / "config.json").read_text())["cfg"]
    env = make_env(0.0, 0.0, 0.0, residual=True, cfg=cfg)
    if method == "residual":
        ag = TD3(env.observation_space.shape[0], 3, cfg["td3"])
        ag.load_state_dict(torch.load(D / f"seed{seed}" / "checkpoints" / f"step_{step}.pt", weights_only=True))
        act = ag.act
    else:
        act = lambda o: np.zeros(3, dtype=np.float32)
    succ, rets, disp = [], [], []
    for i in range(n):
        obs, _ = env.reset(seed=80_000 + 1000 * seed + i, options={"yaw": np.deg2rad([dl, dr])})
        ret, done = 0.0, False
        while not done:
            obs, rew, term, trunc, info = env.step(act(obs)); ret += rew; done = term or trunc
        succ.append(float(info["is_success"])); rets.append(ret)
        disp.append(max(info["disp_left"], info["disp_right"]))
    return dict(deg_l=dl, deg_r=dr, method=method, seed=seed, step=step, success=np.mean(succ),
                return_mean=np.mean(rets), disp_mean_mm=1000 * np.mean(disp))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=50); ap.add_argument("--tag", default="_fig3"); a = ap.parse_args()
    jobs = [(c, "pi_H", s, 0, a.n, a.tag) for c in COMBOS for s in range(10)]
    jobs += [(c, "residual", s, st, a.n, a.tag) for c in COMBOS for s in range(10) for st in STEPS]
    with Pool(28) as p:
        rows = p.map(job, jobs)
    out = config.ROOT / "results" / "fig3" / ("eval.csv" if a.tag == "_fig3" else f"eval{a.tag}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for c in COMBOS:
        line = f"L{c[0]:+3d} R{c[1]:+3d}"
        for m in ("pi_H", "residual"):
            v = [x["success"] for x in rows if (x["deg_l"], x["deg_r"]) == c and x["method"] == m]
            line += f"   {m} {100*np.mean(v):5.1f}%"
        print(line)
    for m in ("pi_H", "residual"):
        print(m, "mean over 9 combos", round(100 * np.mean([x["success"] for x in rows if x["method"] == m]), 1), "%")
