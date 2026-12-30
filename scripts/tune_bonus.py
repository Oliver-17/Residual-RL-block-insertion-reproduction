"""Choose b, the weight of a per-step success bonus added to the reward:

    r_t = -||x_g - x_t|| - lambda (|theta_l| + |theta_r|) - mu ||X_g - X_t||  +  b * 1[success at t]

1[success at t] uses the same test as the evaluation (held block within success_dist of the goal, both
standing blocks tilted < success_tilt and moved < success_disp). One batch of rollouts stores, per episode,
D = sum dist, T = sum tilt, X = sum displacement and S = number of steps in the success state, so the return for
any b is -D - lambda T - mu X + b S.

Reference behaviours (current config, r = 0):
    pi_H              : the hand-engineered controller
    stop_short        : pi_H aiming 2 cm above the goal (what the residual runs learned)
    hover             : never moves
    knock_over / stuck_top : scripted failures (see tune_lambda.make_policy)
    plus learned policies from Fig. 2 round b (checkpoints below)

    cd scripts && PYTHONPATH=/ws:/ws/scripts python tune_bonus.py
Writes results/bonus/summary.csv
"""
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from rrl import config
from rrl.algos import TD3
from rrl.controllers import HandEngineeredController
from rrl.envs import make_env
from tune_lambda import make_policy

torch.set_num_threads(1)
N = 100
BS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5]
RUNS = "/ws/results/runs"
CKPTS = {
    "RL res. inserts (combo s0 150K)": f"{RUNS}/residual_r0_mu0_sig0_lam0.05_fig2b_combo/seed0/checkpoints/step_150000.pt",
    "RL res. stops short (combo s1 400K)": f"{RUNS}/residual_r0_mu0_sig0_lam0.05_fig2b_combo/seed1/checkpoints/step_400000.pt",
    "RL res. knocks (combo s0 500K)": f"{RUNS}/residual_r0_mu0_sig0_lam0.05_fig2b_combo/seed0/checkpoints/step_500000.pt",
    "Only RL (s0 500K)": f"{RUNS}/rl_r0_mu0_sig0_lam0.05_fig2b_default/seed0/checkpoints/step_500000.pt",
}


def episode_parts(env, policy, seed):
    obs, info = env.reset(seed=seed)
    D = T = X = S = 0.0
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        D += info["dist"]
        T += min(abs(info["tilt_left"]), np.pi / 2) + min(abs(info["tilt_right"]), np.pi / 2)
        X += min(float(np.hypot(info["disp_left"], info["disp_right"])), 0.1)
        S += float(info["is_success"])
        done = term or trunc
    tilt = max(abs(info["tilt_left"]), abs(info["tilt_right"]))
    if info["is_success"]:
        outcome = "success"
    elif tilt > np.radians(10):
        outcome = "fallen"
    elif info["dist"] >= 0.01:
        outcome = "short"
    else:
        outcome = "pushed"
    return D, T, X, S, outcome


def run(job):
    name, kind, arg = job
    cfg = config.load()
    if kind == "ckpt":
        c = json.loads((Path(arg).parent.parent / "config.json").read_text())
        env = make_env(0.0, 0.0, 0.0, residual=c["args"]["algo"] == "residual", cfg=cfg)
        agent = TD3(env.observation_space.shape[0], 3, c["cfg"]["td3"])
        agent.load_state_dict(torch.load(arg, weights_only=True))
        policy = agent.act
    elif kind == "stop_short":
        env = make_env(0.0, 0.0, 0.0, cfg=cfg)
        pi_h = HandEngineeredController(cfg=cfg)

        def policy(obs, dz=arg):  # pi_H that believes it is dz lower than it is -> stops dz above the goal
            o = np.array(obs, dtype=float)
            o[2] -= dz * cfg["env"]["pos_obs_scale"]
            return pi_h(o)
    else:
        env = make_env(0.0, 0.0, 0.0, cfg=cfg)
        policy = HandEngineeredController(cfg=cfg) if kind == "pi_h" else make_policy(kind, env)
    return name, [episode_parts(env, policy, 30_000 + i) for i in range(N)]


def main():
    cfg = config.load()
    lam, mu = cfg["env"]["reward_lambda"], cfg["env"]["reward_mu"]
    jobs = ([("pi_H", "pi_h", None), ("stop 1 cm short", "stop_short", 0.01), ("stop 2 cm short", "stop_short", 0.02),
             ("hover", "hover", None), ("knock_over", "knock_over", None), ("stuck_top", "stuck_top", None)]
            + [(k, "ckpt", v) for k, v in CKPTS.items()])
    with Pool(len(jobs)) as pool:
        res = pool.map(run, jobs)

    print(f"lambda = {lam}, mu = {mu}; {N} episodes each, r = 0")
    print(f"{'behaviour':36s} {'succ':>5s} {'fall':>5s} {'short':>6s} {'push':>5s} {'steps in success':>17s}")
    for name, eps in res:
        oc = [e[4] for e in eps]
        S = np.array([e[3] for e in eps])
        print(f"{name:36s} " + " ".join(f"{oc.count(k):5d}" for k in ("success", "fallen", "short", "pushed"))
              + f" {S.mean():17.1f}")

    print("\nmean return per behaviour vs b")
    print(f"{'behaviour':36s}" + "".join(f"{'b=' + str(b):>9s}" for b in BS))
    rows, table = [], {}
    for name, eps in res:
        D, T, X, S = (np.array([e[i] for e in eps]) for i in range(4))
        vals = [(-D - lam * T - mu * X + b * S).mean() for b in BS]
        table[name] = vals
        rows.append(dict(behaviour=name, **{f"b={b}": round(v, 3) for b, v in zip(BS, vals)}))
        print(f"{name:36s}" + "".join(f"{v:9.2f}" for v in vals))

    print("\npi_H split by outcome, mean return vs b")
    name, eps = res[0]
    for oc in ("success", "fallen"):
        sel = [e for e in eps if e[4] == oc]
        if sel:
            D, T, X, S = (np.array([e[i] for e in sel]) for i in range(4))
            print(f"  pi_H {oc:9s} n={len(sel):3d}       " + "".join(f"{(-D - lam * T - mu * X + b * S).mean():9.2f}" for b in BS))

    print("\nkey gaps (want large and positive)")
    gaps = {"pi_H success - stop 2 cm short": None, "stop 2 cm short - pi_H": None}
    sel = [e for e in res[0][1] if e[4] == "success"]
    D, T, X, S = (np.array([e[i] for e in sel]) for i in range(4))
    succ = [(-D - lam * T - mu * X + b * S).mean() for b in BS]
    for label, a, c in [("success(pi_H) - stop 2 cm short", succ, table["stop 2 cm short"]),
                        ("pi_H - hover", table["pi_H"], table["hover"]),
                        ("pi_H - stop 2 cm short", table["pi_H"], table["stop 2 cm short"])]:
        print(f"  {label:34s}" + "".join(f"{x - y:9.2f}" for x, y in zip(a, c)))
    # break-even knock probability p*: inserting (success w.p. 1-p, knock w.p. p) beats stopping short
    knock = [(-np.array([e[0] for e in res[0][1] if e[4] == "fallen"]) - lam * np.array([e[1] for e in res[0][1] if e[4] == "fallen"])
              - mu * np.array([e[2] for e in res[0][1] if e[4] == "fallen"])).mean()] * len(BS)
    pstar = [(s - st) / (s - k) for s, st, k in zip(succ, table["stop 2 cm short"], knock)]
    print(f"  {'knock prob. at which trying = stopping':34s}" + "".join(f"{p*100:8.0f}%" for p in pstar))

    out = config.ROOT / "results" / "bonus"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
