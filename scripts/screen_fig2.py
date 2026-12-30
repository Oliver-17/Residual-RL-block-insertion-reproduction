"""Training-free screening of environment / pi_H settings for a Fig. 2 closer to the paper.

For each setting (geometry x hand start range x pi_H goal-estimate error) it measures, 100 episodes each, r = 0:
  pi_H      : success of the P controller as is                    -> paper: ~0.33 at the start of Fig. 2
  easy fix  : success of the two-phase controller (align above the gap, then descend) with the SAME goal
              estimate -> if this is ~100%, a residual only has to learn "align first", which it learns in
              a few 10K steps (our current problem: the residual curve jumps up instead of rising slowly)
  noisy     : success of the P controller with control noise sigma = 0.3 (roughly an untrained policy that
              heads for the goal) -> > 0 means random exploration can hit a success (Only RL can start learning)
pi_H goal-estimate error e: each episode pi_H aims at goal + U(-e, e) in x and y (an imperfect, uncalibrated
controller; the fix depends on the state, unlike "align first").

    python scripts/screen_fig2.py      -> results/fig2/screen.csv
"""
import copy
import csv
from multiprocessing import Pool

import numpy as np

from rrl import config
from rrl.controllers import HandEngineeredController
from rrl.envs import make_env

N = 100
GEOMS = {  # name: (chamfer, chamfer_direction, clearance per side)
    "slope8 same 2mm (now)": ([0.03, 0.008], "same", 0.002),
    "slope8 same 1mm": ([0.03, 0.008], "same", 0.001),
    "slope8 same 3mm": ([0.03, 0.008], "same", 0.003),
    "45deg 3mm funnel 2mm": (0.003, "mirrored", 0.002),
    "45deg 3mm funnel 1mm": (0.003, "mirrored", 0.001),
    "45deg 5mm funnel 1mm": (0.005, "mirrored", 0.001),
    "slope25 same 2mm": ([0.03, 0.025], "same", 0.002),
    "slope17 same 2mm": ([0.03, 0.017], "same", 0.002),
}
STARTS = [0.02, 0.04]
ERRORS = [0.0, 0.003, 0.006]
import sys
if len(sys.argv) > 1:  # e.g. screen_fig2.py slope25  -> only geometries containing that text, finer error grid
    GEOMS = {k: v for k, v in GEOMS.items() if sys.argv[1] in k}
    ERRORS = [0.0, 0.003, 0.006, 0.009, 0.012]


def make_cfg(geom, start):
    ch, direction, clr = GEOMS[geom]
    cfg = copy.deepcopy(config.load())
    sb = cfg["scene"]["standing_block"]
    sb["chamfer"], sb["chamfer_direction"] = ch, direction
    cfg["scene"]["gap"] = round(cfg["scene"]["held_block"]["size"][0] + 2 * clr, 6)
    cfg["env"]["start_offset_xy"] = start
    return cfg


def rate(cfg, mode, err, sigma):
    c = copy.deepcopy(cfg)
    c["hand_controller"]["mode"] = mode
    env = make_env(0.0, 0.0, sigma, cfg=c)
    pi = HandEngineeredController(cfg=c)
    scale = c["env"]["pos_obs_scale"]
    ok = 0
    for ep in range(N):
        obs, _ = env.reset(seed=60_000 + ep)
        e = np.random.default_rng(ep).uniform(-err, err, 2)   # this episode's goal-estimate error
        done = False
        while not done:
            o = np.array(obs, dtype=float)
            o[:2] -= e * scale          # obs is relative to the goal: shifting it = aiming at goal + e
            obs, r, term, trunc, info = env.step(pi(o))
            done = term or trunc
        ok += info["is_success"]
    return ok / N


def job(j):
    geom, start, err = j
    cfg = make_cfg(geom, start)
    return dict(geom=geom, start=start, err=err, pi_h=rate(cfg, "direct", err, 0.0),
                easy_fix=rate(cfg, "two_phase", err, 0.0), noisy=rate(cfg, "direct", 0.0, 0.3))


def main():
    from rrl import scene
    for g in GEOMS:  # write the scene files once, before the workers
        scene.scene_path(make_cfg(g, 0.02))
    jobs = [(g, s, e) for g in GEOMS for s in STARTS for e in ERRORS]
    with Pool(28) as pool:
        rows = pool.map(job, jobs)
    out = config.ROOT / "results" / "fig2" / (f"screen_{sys.argv[1]}.csv" if len(sys.argv) > 1 else "screen.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'geometry':24s} {'start':>6s} {'err':>5s} {'pi_H':>6s} {'easy fix':>9s} {'noisy':>6s}")
    for r in rows:
        print(f"{r['geom']:24s} {'+-' + str(int(r['start'] * 100)) + 'cm':>6s} {r['err'] * 1000:4.0f}mm "
              f"{r['pi_h'] * 100:5.0f}% {r['easy_fix'] * 100:8.0f}% {r['noisy'] * 100:5.0f}%")


if __name__ == "__main__":
    main()
