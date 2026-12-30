"""pi_H outcome over (controller mode) x (random start offset) x (rotation noise r).

Used to pick a setting whose pi_H matches the paper's: ~35% success at the start of Fig. 2, and a
return that only mildly worsens with r (Fig. 4a).

    python scripts/sweep_pih.py [--n 100] [--workers 28]
Writes results/pih/sweep.csv
"""
import argparse
import copy
import csv
from multiprocessing import Pool

import numpy as np

from rrl import config
from rrl.controllers import HandEngineeredController
from rrl.envs import make_env

MODES = ["two_phase", "direct"]
STARTS = [0.0, 0.02, 0.04]   # start offset: uniform in +-this (m) in x and y
ROTS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
FALLEN = np.radians(10)


def run(job):
    mode, start, r, n = job
    cfg = copy.deepcopy(config.load())
    cfg["hand_controller"]["mode"] = mode
    env = make_env(rot_noise=r, noise_mu=0.0, noise_sigma=0.0, cfg=cfg, start_offset_xy=start)
    pi_h = HandEngineeredController(cfg=cfg)
    out = {"success": 0, "fallen": 0, "moved": 0, "stuck": 0}
    rets = []
    for ep in range(n):
        obs, _ = env.reset(seed=ep)
        ret, done = 0.0, False
        while not done:
            obs, rew, term, trunc, info = env.step(pi_h(obs))
            ret += rew
            done = term or trunc
        rets.append(ret)
        if info["is_success"]:
            out["success"] += 1
        elif max(abs(info["tilt_left"]), abs(info["tilt_right"])) > FALLEN:
            out["fallen"] += 1
        elif max(info["disp_left"], info["disp_right"]) >= cfg["env"]["success_disp"]:
            out["moved"] += 1
        else:
            out["stuck"] += 1
    return {"mode": mode, "start_xy": start, "r": r, "n": n,
            **{k: v / n for k, v in out.items()}, "return_mean": float(np.mean(rets))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=28)
    args = ap.parse_args()
    jobs = [(m, s, r, args.n) for m in MODES for s in STARTS for r in ROTS]
    with Pool(args.workers) as pool:
        rows = pool.map(run, jobs)
    out = config.ROOT / "results" / "pih"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    get = lambda m, s, r: next(x for x in rows if x["mode"] == m and x["start_xy"] == s and x["r"] == r)
    print("success % / fallen % / moved % / stuck %   |   mean return")
    print(f"{'mode':10s} {'start':>6s} " + "".join(f"{'r=' + str(r):>16s}" for r in ROTS))
    for m in MODES:
        for s in STARTS:
            cells = [get(m, s, r) for r in ROTS]
            print(f"{m:10s} {'+-' + str(int(s * 100)) + 'cm':>6s} "
                  + "".join(f"{c['success']*100:4.0f}/{c['fallen']*100:2.0f}/{c['moved']*100:2.0f}/{c['stuck']*100:2.0f}  " for c in cells))
            print(f"{'':17s}" + "".join(f"{c['return_mean']:16.2f}" for c in cells))


if __name__ == "__main__":
    main()
