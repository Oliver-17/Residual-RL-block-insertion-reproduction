"""Fig. 4 evaluation: final average return and success of Residual RL (Q2 config) vs pi_H for every setting.

(a) block rotation r, (b) control noise sigma (mu = 0), (c) control bias mu (sigma = 0.05).
Residual: each seed's checkpoints at 200K, 250K and 300K (for r = 0 the Fig. 2 Q2 runs' checkpoints at the same steps);
the plot uses the 300K one alone and the mean of the three.
pi_H: the residual env with a zero residual (goal error, termination and noise exactly as in training).
Seed s of either method is evaluated on episodes 60000 + 1000 s + i, i < N (deterministic policy; the control
noise of eq. 8 is part of the environment), so pi_H also gets 10 "seeds" and a CI.

    python scripts/eval_fig4.py [--n 100] [--only-pih]   -> results/fig4/eval.csv
"""
import argparse, csv, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
from rrl import config
from rrl.algos import TD3
from rrl.envs import make_env

RUNS = config.ROOT / "results" / "runs"
POINTS = ([("a", r, 0.0, 0.0) for r in (0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)]
          + [("b", 0.0, 0.0, s) for s in (0.01, 0.025, 0.05, 0.075, 0.1)]
          + [("c", 0.0, m, 0.05) for m in (0, 0.05, 0.1, 0.15, 0.2)])


STEPS = (200_000, 250_000, 300_000)   # "final" performance = mean over these checkpoints (single ones are noisy)


TAG = "_fig4"   # "_fig4" = Q2 config, "_fig4q3" = Q3 config (--tag)


def run_dir(r, mu, sig, tag=None):
    tag = tag or TAG
    if (r, mu, sig) == (0, 0, 0):
        return RUNS / ("residual_r0_mu0_sig0_lam0.05_fig2q_Q3" if tag == "_fig4q3" else "residual_r0_mu0_sig0_lam0.05_fig2q_Q2")
    return RUNS / f"residual_r{r:g}_mu{mu:g}_sig{sig:g}_lam0.05{tag}"


def job(j):
    panel, r, mu, sig, method, seed, step, n, tag = j
    d = run_dir(r, mu, sig, tag)
    cfg = json.loads((d / f"seed{seed}" / "config.json").read_text())["cfg"]
    env = make_env(r, mu, sig, residual=True, cfg=cfg)
    if method == "residual":
        agent = TD3(env.observation_space.shape[0], 3, cfg["td3"])
        agent.load_state_dict(torch.load(d / f"seed{seed}" / "checkpoints" / f"step_{step}.pt", weights_only=True))
        act = agent.act
    else:
        act = lambda o: np.zeros(3, dtype=np.float32)
    rets, succ = [], []
    for i in range(n):
        obs, _ = env.reset(seed=60_000 + 1000 * seed + i)
        ret, done = 0.0, False
        while not done:
            obs, rew, term, trunc, info = env.step(act(obs))
            ret += rew
            done = term or trunc
        rets.append(ret)
        succ.append(float(info["is_success"]))
    return dict(panel=panel, rot=r, mu=mu, sigma=sig, method=method, seed=seed, step=step,
                return_mean=float(np.mean(rets)), success=float(np.mean(succ)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--only-pih", action="store_true")
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--tag", default="_fig4")
    args = ap.parse_args()
    jobs = [(p, r, mu, sig, "pi_H", s, 0, args.n, args.tag) for p, r, mu, sig in POINTS for s in range(10)]
    if not args.only_pih:
        jobs += [(p, r, mu, sig, "residual", s, st, args.n, args.tag) for p, r, mu, sig in POINTS for s in range(10) for st in STEPS]
    print(len(jobs), "jobs", flush=True)
    with Pool(args.workers) as pool:
        rows = pool.map(job, jobs)
    out = config.ROOT / "results" / "fig4" / ("eval_pih.csv" if args.only_pih else ("eval.csv" if args.tag == "_fig4" else f"eval{args.tag}.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
