"""Choose lambda in eq. (6) from pi_H rollouts.

pi_H does not look at the reward, so its trajectories do not depend on lambda. We roll it out once in
every Fig. 4 setting, store per episode
    D = sum_t ||x_g - x_t||          (distance part)
    T = sum_t (|theta_l| + |theta_r|) (tilt part, |theta| capped at 90 deg)
and evaluate  return(lambda) = -(D + lambda * T)  for many lambdas offline.

Reference behaviours (r = 0, no noise):
    hover      : never descends (stays above the blocks)              -> "not trying"
    knock_over : goes down 4 mm off-centre (lands on a block's edge)  -> knocks the block over
    stuck_top  : goes down 1.5 cm off-centre (lands on a block's top) -> blocked, block stays up

    python scripts/tune_lambda.py
"""
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from rrl.controllers import HandEngineeredController
from rrl.envs import make_env

OUT = Path("results/lambda")
LAMBDAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
ROT = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
SIGMA = [0.01, 0.03, 0.05, 0.07, 0.1]
MU = [0.0, 0.05, 0.1, 0.15, 0.2]
N = 100


def episode_parts(env, policy, seed):
    obs, info = env.reset(seed=seed)
    D = T = 0.0
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        D += info["dist"]
        T += min(abs(info["tilt_left"]), np.pi / 2) + min(abs(info["tilt_right"]), np.pi / 2)
        done = term or trunc
    tilt = max(abs(info["tilt_left"]), abs(info["tilt_right"]))
    outcome = "success" if info["is_success"] else ("fallen" if tilt > np.radians(10) else "not_inserted")
    return D, T, outcome


def make_policy(kind, env):
    pi_h = HandEngineeredController()
    if kind == "pi_h":
        return pi_h
    if kind == "hover":
        return lambda obs: np.zeros(3)
    if kind == "stuck_top":
        def stuck_top(obs):
            ee = obs[:3] / 10.0
            return np.clip(0.5 * (np.array([0.015, 0.0, 0.03]) - ee) / 0.02, -1, 1)
        return stuck_top
    if kind == "knock_over":
        def knock_over(obs):
            ee = obs[:3] / 10.0
            return np.clip(0.5 * (np.array([0.004, 0.0, 0.03]) - ee) / 0.02, -1, 1)
        return knock_over
    raise ValueError(kind)


def run(job):
    group, value, kind, r, mu, sigma = job
    env = make_env(rot_noise=r, noise_mu=mu, noise_sigma=sigma)
    pol = make_policy(kind, env)
    parts = [episode_parts(env, pol, s) for s in range(N)]
    return group, value, kind, parts


def ret(parts, lam):
    return np.array([-(D + lam * T) for D, T, _ in parts])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = ([("rot", r, "pi_h", r, 0.0, 0.0) for r in ROT]
            + [("noise", s, "pi_h", 0.0, 0.0, s) for s in SIGMA]
            + [("bias", m, "pi_h", 0.0, m, 0.05) for m in MU]
            + [("ref", 0, k, 0.0, 0.0, 0.0) for k in ("hover", "knock_over", "stuck_top")])
    with Pool(16) as pool:
        results = pool.map(run, jobs)

    rows = []
    for group, value, kind, parts in results:
        for D, T, outcome in parts:
            rows.append(dict(group=group, value=value, policy=kind, D=D, T=T, outcome=outcome))
    with open(OUT / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by = {(g, v, k): p for g, v, k, p in results}
    refs = {k: by[("ref", 0, k)] for k in ("hover", "knock_over", "stuck_top")}
    print("Reference behaviours (r=0): mean D, mean T, outcome")
    for k, p in refs.items():
        oc = {o: sum(1 for *_, x in p if x == o) for o in ("success", "fallen", "not_inserted")}
        print(f"  {k:6s} D={np.mean([d for d, _, _ in p]):6.3f}  T={np.mean([t for _, t, _ in p]):7.3f}  {oc}")

    # Mean return of pi_H over outcomes, pooled over all noisy settings
    pooled = [x for (g, v, k), p in by.items() if g != "ref" for x in p]

    print("\nlambda   hover  knock  stuck  | knock/hover | pi_H by outcome: success fallen not-ins |"
          " monotonic: rot noise bias")
    summary = []
    for lam in LAMBDAS:
        h, n, s = (ret(refs[k], lam).mean() for k in ("hover", "knock_over", "stuck_top"))
        by_out = {o: np.mean([-(D + lam * T) for D, T, x in pooled if x == o]) for o in ("success", "fallen", "not_inserted")}
        mono = {}
        for g, vals in (("rot", ROT), ("noise", SIGMA), ("bias", MU)):
            means = [ret(by[(g, v, "pi_h")], lam).mean() for v in vals]
            mono[g] = all(b <= a + 1e-9 for a, b in zip(means, means[1:]))
        print(f"{lam:6.2f}  {h:6.2f}  {n:6.2f}  {s:6.2f}  |   {n / h:6.2f}    |"
              f"           {by_out['success']:7.2f} {by_out['fallen']:7.2f} {by_out['not_inserted']:7.2f} |"
              f"            {'Y' if mono['rot'] else 'n'}    {'Y' if mono['noise'] else 'n'}     {'Y' if mono['bias'] else 'n'}")
        summary.append(dict(lam=lam, hover=h, knock_over=n, stuck_top=s, **{f"mono_{k}": v for k, v in mono.items()},
                            **{f"pi_h_{k}": v for k, v in by_out.items()}))

    print("\npi_H mean return per setting:")
    for g, vals in (("rot", ROT), ("noise", SIGMA), ("bias", MU)):
        print(f"  {g}")
        for lam in LAMBDAS:
            means = [ret(by[(g, v, "pi_h")], lam).mean() for v in vals]
            print(f"    lambda {lam:5.2f}: " + "  ".join(f"{m:7.2f}" for m in means))

    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"\nwrote {OUT / 'episodes.csv'} and {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()
