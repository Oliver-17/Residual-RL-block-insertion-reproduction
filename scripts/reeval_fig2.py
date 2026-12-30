"""Re-evaluate the Fig. 2 runs' checkpoints with more episodes, and score success with several
block-displacement thresholds (the success criterion only; the reward the agents trained on is unchanged).

    python scripts/reeval_fig2.py [--n 100] [--workers 28] [--tag _fig2]
Writes results/fig2/reeval_episodes.csv (one row per episode) and results/fig2/reeval_summary.csv.
"""
import argparse
import csv
import json
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

from rrl import config
from rrl.algos import TD3
from rrl.controllers import HandEngineeredController
from rrl.envs import make_env

SEED0 = 50000          # not the training-time eval seeds
THRESHOLDS = [0.005, 0.015, 0.02]   # max horizontal displacement of either standing block [m]


def episodes(policy, env, n):
    out = []
    for i in range(n):
        obs, _ = env.reset(seed=SEED0 + i)
        ret, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            ret += r
            done = term or trunc
        out.append(dict(ep=i, ret=ret, dist=info["dist"],
                        tilt=max(abs(info["tilt_left"]), abs(info["tilt_right"])),
                        disp=max(info["disp_left"], info["disp_right"])))
    return out


def job(j):
    group, seed, step, ck, n = j
    if ck is None:  # pi_H alone = residual env with a zero residual (so pi_H's goal_error is drawn per episode)
        cfg = json.loads(Path(step).read_text())["cfg"] if step else config.load()
        env = make_env(0, 0, 0, residual=True, cfg=cfg)
        policy = lambda o: np.zeros(3)
        step = 0
    else:
        c = json.loads((Path(ck).parent.parent / "config.json").read_text())
        cfg = c["cfg"]
        env = make_env(0, 0, 0, residual=c["args"]["algo"] == "residual", cfg=cfg)
        agent = TD3(env.observation_space.shape[0], 3, cfg["td3"])
        agent.load_state_dict(torch.load(ck, weights_only=True))
        policy = agent.act
    return [dict(group=group, seed=seed, step=step, **e) for e in episodes(policy, env, n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--tag", default="_fig2")
    args = ap.parse_args()
    cfg = config.load()
    runs = config.ROOT / "results" / "runs"
    cfgs = sorted(runs.glob(f"*{args.tag}_*/seed*/config.json"))   # pi_H with the runs' own config
    jobs = [("pi_H", 0, str(cfgs[0]) if cfgs else 0, None, args.n)]
    for d in sorted(runs.glob(f"*{args.tag}_*/seed*")):
        group = d.parent.name.split("_")[0] + d.parent.name.split(args.tag)[1]   # e.g. residual_combo, rl_default
        seed = int(d.name[4:])
        for ck in sorted((d / "checkpoints").glob("step_*.pt")):
            jobs.append((group, seed, int(re.findall(r"\d+", ck.name)[0]), str(ck), args.n))
    print(len(jobs), "policies x", args.n, "episodes")
    with Pool(args.workers) as pool:
        rows = [r for part in pool.map(job, jobs) for r in part]

    out = config.ROOT / "results" / "fig2"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "reeval_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    e = cfg["env"]
    summary = []
    keys = sorted({(r["group"], r["seed"], r["step"]) for r in rows})
    for g, s, st in keys:
        ep = [r for r in rows if (r["group"], r["seed"], r["step"]) == (g, s, st)]
        base = np.array([r["dist"] < e["success_dist"] and r["tilt"] < e["success_tilt"] for r in ep])
        disp = np.array([r["disp"] for r in ep])
        row = dict(group=g, seed=s, step=st, return_mean=np.mean([r["ret"] for r in ep]),
                   reached=base.mean(), fallen=np.mean([r["tilt"] > np.radians(10) for r in ep]),
                   disp_median_mm=np.median(disp) * 1000)
        for t in THRESHOLDS:
            row[f"success_{t*1000:g}mm"] = (base & (disp < t)).mean()
        summary.append(row)
    with open(out / "reeval_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    print(f"{'group':18s} {'step':>7s} " + " ".join(f"{'<' + format(t*1000, 'g') + 'mm':>14s}" for t in THRESHOLDS)
          + f" {'disp med mm':>12s} {'return':>8s}   (success: mean over seeds [per seed])")
    for g in sorted({k[0] for k in keys}, key=lambda x: (x != "pi_H", x)):
        for st in sorted({k[2] for k in keys if k[0] == g}):
            rs = [r for r in summary if r["group"] == g and r["step"] == st]
            cells = []
            for t in THRESHOLDS:
                v = [r[f"success_{t*1000:g}mm"] for r in rs]
                cells.append(f"{np.mean(v)*100:3.0f} [" + ",".join(f"{x*100:.0f}" for x in v) + "]")
            print(f"{g:18s} {st:7d} " + " ".join(f"{c:>14s}" for c in cells)
                  + f" {np.mean([r['disp_median_mm'] for r in rs]):12.1f} {np.mean([r['return_mean'] for r in rs]):8.2f}")


if __name__ == "__main__":
    main()
