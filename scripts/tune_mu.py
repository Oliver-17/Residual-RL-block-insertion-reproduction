"""Choose mu, the weight of the standing-block displacement term of eq. (7).

    r_t = -||x_g - x_t|| - lambda (|theta_l| + |theta_r|) - mu ||X_g - X_t||

One batch of rollouts stores, per episode, D = sum dist, T = sum tilt (capped) and
X = sum displacement (capped at 10 cm); the return for any (lambda, mu) is then -D - lambda T - mu X.

Reference behaviours:
    pi_h       : the hand-engineered controller at several rotation noises r
    hover      : never descends                                  -> "not trying"
    knock_over : goes down 4 mm off-centre                       -> knocks a block over
    stuck_top  : goes down 1.5 cm off-centre                     -> lands on a block's top
    shove      : Only-RL policy that pushes a standing block ~4 cm aside and drops in (pilot 11)

    python scripts/tune_mu.py [--shove CKPT]
Writes results/mu/summary.csv
"""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from rrl import config
from rrl.algos import TD3
from rrl.envs import make_env
from tune_lambda import make_policy

N = 50
MUS = [0.0, 0.3, 1.0, 3.0, 10.0]
SHOVE = "/ws/results/runs/rl_r0.25_mu0_sig0_lam0.05_p11_default/seed0/checkpoints/step_50000.pt"


def episode_parts(env, policy, seed):
    obs, info = env.reset(seed=seed)
    D = T = X = 0.0
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        D += info["dist"]
        T += min(abs(info["tilt_left"]), np.pi / 2) + min(abs(info["tilt_right"]), np.pi / 2)
        X += min(float(np.hypot(info["disp_left"], info["disp_right"])), 0.1)
        done = term or trunc
    tilt = max(abs(info["tilt_left"]), abs(info["tilt_right"]))
    moved = max(info["disp_left"], info["disp_right"]) >= 0.005
    if info["is_success"]:
        outcome = "success"
    elif tilt > np.radians(10):
        outcome = "fallen"
    elif moved and info["dist"] < 0.01:
        outcome = "moved"
    else:
        outcome = "not_inserted"
    return D, T, X, outcome


def run(job):
    name, kind, r, ckpt = job
    env = make_env(rot_noise=r, noise_mu=0.0, noise_sigma=0.0)
    if kind == "ckpt":
        run_cfg = json.loads((Path(ckpt).parent.parent / "config.json").read_text())["cfg"]
        agent = TD3(env.observation_space.shape[0], 3, run_cfg["td3"])
        agent.load_state_dict(torch.load(ckpt, weights_only=True))
        policy = agent.act
    else:
        policy = make_policy(kind, env)
    return name, r, [episode_parts(env, policy, 10_000 + i) for i in range(N)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shove", default=SHOVE)
    args = ap.parse_args()
    lam = config.load()["env"]["reward_lambda"]
    jobs = ([(f"pi_h r={r:g}", "pi_h", r, None) for r in (0.0, 0.1, 0.2, 0.25, 0.3)]
            + [(k, k, 0.0, None) for k in ("hover", "knock_over", "stuck_top")]
            + [("shove (Only RL)", "ckpt", 0.25, args.shove)])
    with Pool(len(jobs)) as pool:
        res = pool.map(run, jobs)

    print(f"lambda = {lam}; outcomes per behaviour ({N} episodes)")
    for name, r, eps in res:
        oc = [e[3] for e in eps]
        X = np.array([e[2] for e in eps])
        print(f"  {name:18s} " + "  ".join(f"{k} {oc.count(k):2d}" for k in ("success", "fallen", "moved", "not_inserted"))
              + f"   mean sum-disp {X.mean():.3f}")

    print("\nmean return per behaviour vs mu")
    print(f"{'behaviour':18s}" + "".join(f"{'mu=' + str(m):>10}" for m in MUS))
    rows = []
    for name, r, eps in res:
        D, T, X = (np.array([e[i] for e in eps]) for i in range(3))
        vals = [(-D - lam * T - m * X).mean() for m in MUS]
        rows.append(dict(behaviour=name, **{f"mu={m}": round(v, 3) for m, v in zip(MUS, vals)}))
        print(f"{name:18s}" + "".join(f"{v:10.2f}" for v in vals))

    print("\npi_H by outcome (all r pooled), mean return vs mu")
    pooled = [e for name, r, eps in res if name.startswith("pi_h") for e in eps]
    for oc in ("success", "fallen", "moved", "not_inserted"):
        sel = [e for e in pooled if e[3] == oc]
        if not sel:
            continue
        D, T, X = (np.array([e[i] for e in sel]) for i in range(3))
        print(f"  {oc:14s} n={len(sel):3d}" + "".join(f"{(-D - lam * T - m * X).mean():10.2f}" for m in MUS))

    out = config.ROOT / "results" / "mu"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
