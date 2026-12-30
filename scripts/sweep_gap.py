"""pi_H success vs block rotation for several gap clearances (choosing the task difficulty).

The paper only says "a sufficiently large gap"; this sweep shows how the clearance changes the
Fig. 4(a) setting (rotation noise r) for the hand-engineered controller.

    python scripts/sweep_gap.py [--n 100] [--workers 28]
Writes results/gap/pi_h_vs_gap.csv
"""
import argparse
import copy
import csv
from multiprocessing import Pool

import numpy as np

from rrl import config
from rrl.controllers import HandEngineeredController
from rrl.envs import make_env

FALLEN = 0.17
CLEARANCES_MM = [1.0, 1.5, 2.0, 2.5, 3.0]   # per side
ROTS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]


def cfg_for(clear_mm):
    cfg = copy.deepcopy(config.load())
    held_x = cfg["scene"]["held_block"]["size"][0]
    cfg["scene"]["gap"] = held_x + 2 * clear_mm / 1000
    return cfg


def run(args):
    clear_mm, r, n = args
    cfg = cfg_for(clear_mm)
    env = make_env(rot_noise=r, noise_mu=0.0, noise_sigma=0.0, cfg=cfg)
    pi_h = HandEngineeredController(cfg=cfg)
    rets, succ, fallen = [], [], []
    for ep in range(n):
        obs, _ = env.reset(seed=ep)
        ret, done = 0.0, False
        while not done:
            obs, rew, term, trunc, info = env.step(pi_h(obs))
            ret += rew
            done = term or trunc
        rets.append(ret)
        succ.append(info["is_success"])
        fallen.append(max(abs(info["tilt_left"]), abs(info["tilt_right"])) > FALLEN)
    return {"clearance_mm": clear_mm, "r": r, "n": n, "success": np.mean(succ),
            "fallen": np.mean(fallen), "return_mean": np.mean(rets)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=28)
    args = ap.parse_args()
    for c in CLEARANCES_MM:  # generate each scene variant once before the workers start
        make_env(0.0, 0.0, 0.0, cfg=cfg_for(c))
    jobs = [(c, r, args.n) for c in CLEARANCES_MM for r in ROTS]
    with Pool(args.workers) as pool:
        rows = pool.map(run, jobs)
    out = config.ROOT / "results" / "gap"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pi_h_vs_gap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("pi_H success % (fallen %) vs rotation noise r")
    print("clear/side " + "".join(f"{r:>12}" for r in ROTS))
    for c in CLEARANCES_MM:
        cells = [next(x for x in rows if x["clearance_mm"] == c and x["r"] == r) for r in ROTS]
        print(f"{c:6.1f} mm  " + "".join(f"{x['success']*100:6.0f} ({x['fallen']*100:3.0f})" for x in cells))
    print("\nreturn (lambda from config)")
    for c in CLEARANCES_MM:
        cells = [next(x for x in rows if x["clearance_mm"] == c and x["r"] == r) for r in ROTS]
        print(f"{c:6.1f} mm  " + "".join(f"{x['return_mean']:12.2f}" for x in cells))


if __name__ == "__main__":
    main()
