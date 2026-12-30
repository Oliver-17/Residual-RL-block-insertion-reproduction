"""Re-evaluate Fig. 2 checkpoints WITH exploration noise on the policy output (as in training / rlkit's
'exploration' success), to test whether the paper's Fig. 2 success could be measured with noise.

policy(obs) = clip(actor(obs) + N(0, sigma), -1, 1); for pi_H alone the zero residual gets the same noise.
100 episodes per checkpoint, the same fixed episode seeds as reeval_fig2.py.

    python scripts/reeval_noisy.py  -> results/fig2/reeval_noisy.csv
"""
import csv, json, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
from rrl import config
from rrl.algos import TD3
from rrl.envs import make_env

RUNS = config.ROOT / "results" / "runs"
R = "residual_r0_mu0_sig0_lam0.05"
GROUPS = {"Q2": f"{R}_fig2q_Q2", "Q3": f"{R}_fig2q_Q3", "D1": f"{R}_fig2full_D1"}
SIGMAS = [0.03, 0.1]
N, SEED0 = 100, 60_000


def job(j):
    group, seed, step, ck, sigma = j
    cfgfile = Path(ck).parent.parent / "config.json" if ck else Path(step)
    cfg = json.loads(Path(cfgfile).read_text())["cfg"]
    env = make_env(0, 0, 0, residual=True, cfg=cfg)
    if ck:
        agent = TD3(env.observation_space.shape[0], 3, cfg["td3"])
        agent.load_state_dict(torch.load(ck, weights_only=True))
        act = agent.act
    else:
        act = lambda o: np.zeros(3, dtype=np.float32)
        step = 0
    rng = np.random.default_rng(12345 + seed)
    ok = 0
    for i in range(N):
        obs, _ = env.reset(seed=SEED0 + i)
        done = False
        while not done:
            a = np.clip(act(obs) + rng.normal(0, sigma, 3), -1, 1)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        ok += info["is_success"]
    return dict(group=group, sigma=sigma, seed=seed, step=step, success=ok / N)


def main():
    jobs = []
    for sigma in SIGMAS:
        for g, run in GROUPS.items():
            cfg0 = sorted((RUNS / run).glob("seed*/config.json"))[0]
            jobs.append((g, 0, str(cfg0), None, sigma))          # pi_H with this group's env
            for d in sorted((RUNS / run).glob("seed*")):
                for ck in sorted(d.glob("checkpoints/step_*.pt")):
                    jobs.append((g, int(d.name[4:]), int(re.findall(r"\d+", ck.name)[0]), str(ck), sigma))
    print(len(jobs), "jobs", flush=True)
    with Pool(28) as p:
        rows = p.map(job, jobs)
    out = config.ROOT / "results" / "fig2" / "reeval_noisy.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
