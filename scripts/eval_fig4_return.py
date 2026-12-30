"""Fig. 4 with the paper's metric: average return of fixed 50-step episodes.

Our training episodes end on success (and Q3 adds a success bonus), so their returns have different lengths and
cannot be put next to the paper's Fig. 4 (final average return). Here every policy (Q2, Q3, pi_H) is evaluated
on full 50-step episodes with terminate_on_success = False and no bonus, and two returns are summed per episode:
  ret6   = sum_t -||x_g - x_t|| - lambda (|theta_l| + |theta_r|)      (paper eq. 6, lambda = 0.05)
  retenv = the environment reward without the bonus (eq. 6 + our displacement term)
Checkpoints 200K/250K/300K as in eval_fig4.py; episodes 60000 + 1000 s + i.

    python scripts/eval_fig4_return.py [--n 50]   -> results/fig4/eval_return.csv
"""
import argparse, csv, json, copy
from multiprocessing import Pool
import numpy as np
import torch
torch.set_num_threads(1)
from rrl import config
from rrl.algos import TD3
from rrl.envs import make_env
from scripts.eval_fig4 import POINTS, STEPS, run_dir


def job(j):
    panel, r, mu, sig, method, tag, seed, step, n = j
    d = run_dir(r, mu, sig, tag)
    cfg = copy.deepcopy(json.loads((d / f"seed{seed}" / "config.json").read_text())["cfg"])
    cfg["env"]["terminate_on_success"] = False
    cfg["env"]["reward_bonus"] = 0.0
    lam = cfg["env"]["reward_lambda"]
    env = make_env(r, mu, sig, residual=True, cfg=cfg)
    if method == "residual":
        agent = TD3(env.observation_space.shape[0], 3, cfg["td3"])
        agent.load_state_dict(torch.load(d / f"seed{seed}" / "checkpoints" / f"step_{step}.pt", weights_only=True))
        act = agent.act
    else:
        act = lambda o: np.zeros(3, dtype=np.float32)
    r6, renv, succ = [], [], []
    for i in range(n):
        obs, _ = env.reset(seed=60_000 + 1000 * seed + i)
        a6 = ae = 0.0
        done = False
        while not done:
            obs, rew, term, trunc, info = env.step(act(obs))
            a6 += -info["dist"] - lam * (min(abs(info["tilt_left"]), np.pi / 2) + min(abs(info["tilt_right"]), np.pi / 2))
            ae += rew
            done = term or trunc
        r6.append(a6); renv.append(ae); succ.append(float(info["is_success"]))
    return dict(panel=panel, rot=r, mu=mu, sigma=sig, method=method if method == "pi_H" else ("Q3" if tag == "_fig4q3" else "Q2"),
                seed=seed, step=step, ret6=float(np.mean(r6)), retenv=float(np.mean(renv)), success_end=float(np.mean(succ)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args()
    jobs = [(p, r, mu, sig, "pi_H", "_fig4", s, 0, a.n) for p, r, mu, sig in POINTS for s in range(10)]
    jobs += [(p, r, mu, sig, "residual", tag, s, st, a.n) for tag in ("_fig4", "_fig4q3")
             for p, r, mu, sig in POINTS for s in range(10) for st in STEPS]
    print(len(jobs), "jobs", flush=True)
    with Pool(a.workers) as pool:
        rows = pool.map(job, jobs, chunksize=4)
    out = config.ROOT / "results" / "fig4" / "eval_return.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
