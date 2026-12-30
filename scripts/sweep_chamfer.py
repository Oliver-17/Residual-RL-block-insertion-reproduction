"""pi_H outcome over (chamfer) x (clearance) x (random start offset) x (rotation noise r), direct P controller.

Used to pick a setting whose pi_H matches the paper's: ~35% success at the start of Fig. 2, and a
return that only mildly worsens with r (Fig. 4a).

    python scripts/sweep_chamfer.py [--n 100] [--workers 28]
Writes results/pih/sweep_chamfer.csv
"""
import argparse
import copy
import csv
from multiprocessing import Pool

import numpy as np

from rrl import config, scene
from rrl.controllers import HandEngineeredController
from rrl.envs import make_env

CHAMFERS = [0.0, 0.003, 0.005, 0.01]
SLOPES = [[0.03, d] for d in (0.003, 0.005, 0.008, 0.012, 0.017)]
SAME_SLOPES = [[0.03, d] for d in (0.005, 0.008, 0.012, 0.017, 0.025)]
DIRECTION = "mirrored"  # whole top sloped, drop d
CLEARANCES = [0.001, 0.002]  # per side
STARTS = [0.02, 0.04]   # start offset: uniform in +-this (m) in x and y
ROTS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
FALLEN = np.radians(10)


def make_cfg(chamfer, clr):
    cfg = copy.deepcopy(config.load())
    cfg["hand_controller"]["mode"] = "direct"
    cfg["scene"]["standing_block"]["chamfer"] = chamfer
    cfg["scene"]["standing_block"]["chamfer_direction"] = DIRECTION
    cfg["scene"]["gap"] = round(cfg["scene"]["held_block"]["size"][0] + 2 * clr, 6)
    return cfg


def _init(ch, dr):  # workers are forked, but set globals explicitly anyway
    global CHAMFERS, DIRECTION
    CHAMFERS, DIRECTION = ch, dr


def run(job):
    chamfer, clr, start, r, n = job
    cfg = make_cfg(chamfer, clr)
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
    return {"chamfer": str(chamfer), "clearance": clr, "start_xy": start, "r": r, "n": n,
            **{k: v / n for k, v in out.items()}, "return_mean": float(np.mean(rets))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--slopes", action="store_true", help="whole-top slopes instead of 45 deg chamfers")
    ap.add_argument("--same", action="store_true", help="whole-top slopes, both falling the same way (paper)")
    args = ap.parse_args()
    global CHAMFERS, DIRECTION
    if args.slopes:
        CHAMFERS = SLOPES
    if args.same:
        CHAMFERS, DIRECTION = SAME_SLOPES, "same"
    for c in CHAMFERS:
        for k in CLEARANCES:
            scene.scene_path(make_cfg(c, k))  # write scene files once, before the workers
    jobs = [(c, k, s, r, args.n) for c in CHAMFERS for k in CLEARANCES for s in STARTS for r in ROTS]
    with Pool(args.workers, initializer=_init, initargs=(CHAMFERS, DIRECTION)) as pool:
        rows = pool.map(run, jobs)
    out = config.ROOT / "results" / "pih"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ("sweep_slope_same.csv" if args.same else "sweep_slope.csv" if args.slopes else "sweep_chamfer.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    get = lambda c, k, s, r: next(x for x in rows if x["chamfer"] == str(c) and x["clearance"] == k
                                  and x["start_xy"] == s and x["r"] == r)
    print("success % / fallen % / moved % / stuck %   |   mean return")
    print(f"{'chamf/clr':10s} {'start':>6s} " + "".join(f"{'r=' + str(r):>16s}" for r in ROTS))
    for c in CHAMFERS:
      for k in CLEARANCES:
        for s in STARTS:
            cells = [get(c, k, s, r) for r in ROTS]
            print(f"{(c[1] if isinstance(c, list) else c)*1000:3.0f}mm/{k*1000:.0f}mm {'+-' + str(int(s * 100)) + 'cm':>6s} "
                  + "".join(f"{c['success']*100:4.0f}/{c['fallen']*100:2.0f}/{c['moved']*100:2.0f}/{c['stuck']*100:2.0f}  " for c in cells))
            print(f"{'':17s}" + "".join(f"{c['return_mean']:16.2f}" for c in cells))


if __name__ == "__main__":
    main()
