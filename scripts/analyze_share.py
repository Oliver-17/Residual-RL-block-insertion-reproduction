"""How much of the executed motion comes from pi_H and how much from the learned residual, along the task.

Final Fig. 2 policies (Q2 and Q3, 500K steps, 10 seeds), r = 0 env as trained (episode ends on success).
Every step records the held block's position relative to the goal, pi_H's command and the residual actually
executed (executed - pi_H, so clipping to [-1, 1] is accounted for), in metres (x action_scale).

    python scripts/analyze_share.py [--n 30]   -> results/share/steps.csv
"""
import argparse, csv, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1)
from rrl import config
from rrl.algos import TD3
from rrl.envs import make_env

RUNS = config.ROOT / "results" / "runs"


def job(j):
    name, seed, n = j
    d = RUNS / f"residual_r0_mu0_sig0_lam0.05_fig2q_{name}" / f"seed{seed}"
    cfg = json.loads((d / "config.json").read_text())["cfg"]
    env = make_env(0, 0, 0, residual=True, cfg=cfg)
    sc = cfg["env"]["action_scale"]; ps = cfg["env"]["pos_obs_scale"]
    ag = TD3(env.observation_space.shape[0], 3, cfg["td3"])
    ag.load_state_dict(torch.load(d / "checkpoints" / "step_500000.pt", weights_only=True))
    rows = []
    for i in range(n):
        obs, _ = env.reset(seed=90_000 + 1000 * seed + i)
        done, t = False, 0
        while not done:
            held = obs[9:12] / ps
            f = obs[3:6]
            obs, r, term, trunc, info = env.step(ag.act(obs))
            base = np.asarray(info["pi_h_action"]) * sc; exe = np.asarray(info["executed_action"]) * sc
            res = exe - base
            rows.append(dict(cfg=name, seed=seed, ep=i, t=t, dx=held[0], dy=held[1], dz=held[2], fz=f[2], fnorm=float(np.linalg.norm(f)),
                             bx=base[0], by=base[1], bz=base[2], rx=res[0], ry=res[1], rz=res[2],
                             success=int(info["is_success"]), done=int(term or trunc)))
            done = term or trunc; t += 1
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=30); ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    jobs = [(c, s, a.n) for c in ("Q2", "Q3") for s in range(10)]
    with Pool(a.workers) as p:
        out = [r for rows in p.map(job, jobs) for r in rows]
    o = config.ROOT / "results" / "share" / "steps.csv"; o.parent.mkdir(parents=True, exist_ok=True)
    with open(o, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("wrote", o, len(out), "steps")


if __name__ == "__main__":
    main()
