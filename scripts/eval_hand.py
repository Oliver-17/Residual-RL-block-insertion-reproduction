"""Gate G3: evaluate the hand-engineered controller pi_H.

    MUJOCO_GL=egl python scripts/eval_hand.py            # gain comparison + full evaluation + videos
    python scripts/eval_hand.py --skip-gains --no-video  # only the evaluation with configs/base.yaml

Part A compares proportional gains kp. Part B evaluates pi_H (kp from the config) in every setting
of the paper's Fig. 4 -- these numbers are the 'Hand-Engineered' curves of Fig. 4 (a)(b)(c).
Results: results/phase3/pi_h_eval.csv, videos in results/videos/.
"""
import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from rrl import config
from rrl.controllers import HandEngineeredController
from rrl.envs import make_env

OUT = Path("results/phase3")
FALLEN = np.radians(10)

ROT = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]          # Fig. 4(a)
SIGMA = [0.01, 0.03, 0.05, 0.07, 0.1]                 # Fig. 4(b), mu = 0
MU = [0.0, 0.05, 0.1, 0.15, 0.2]                      # Fig. 4(c), sigma = 0.05


def run_setting(args):
    """Run n episodes of pi_H in one setting; return summary statistics."""
    setting, n, kp = args
    env = make_env(rot_noise=setting["r"], noise_mu=setting["mu"], noise_sigma=setting["sigma"])
    pi_h = HandEngineeredController(kp=kp) if kp is not None else HandEngineeredController()
    rets, succ, fallen, blocked, reach = [], [], [], [], []
    for ep in range(n):
        obs, info = env.reset(seed=ep)
        ret, done, t, t_reach = 0.0, False, 0, None
        while not done:
            obs, r, term, trunc, info = env.step(pi_h(obs))
            ret += r
            t += 1
            if t_reach is None and info["dist"] < 0.01:
                t_reach = t
            done = term or trunc
        tilt = max(abs(info["tilt_left"]), abs(info["tilt_right"]))
        rets.append(ret)
        succ.append(info["is_success"])
        fallen.append(tilt > FALLEN)
        blocked.append(info["dist"] >= 0.01 and tilt <= FALLEN)
        reach.append(t_reach if t_reach is not None else np.nan)
    rets = np.array(rets)
    return {**setting, "kp": kp, "n": n,
            "success": np.mean(succ), "return_mean": rets.mean(),
            "return_ci95": 1.96 * rets.std(ddof=1) / np.sqrt(n),
            "fallen": np.mean(fallen), "not_inserted": np.mean(blocked),
            "steps_to_goal": np.nanmean(reach) if not np.all(np.isnan(reach)) else np.nan}


def table(rows, keys):
    head = "  ".join(f"{k:>8s}" for k in keys) + "   success   fallen  not-ins   return (95% CI)   steps-to-goal"
    print(head)
    for r in rows:
        print("  ".join(f"{r[k]:8.2f}" if r[k] is not None else f"{'-':>8s}" for k in keys)
              + f"   {r['success']:6.0%}   {r['fallen']:6.0%}  {r['not_inserted']:6.0%}"
              + f"   {r['return_mean']:8.2f} +- {r['return_ci95']:5.2f}   {r['steps_to_goal']:8.1f}")


def setting(r=0.0, mu=0.0, sigma=0.0, exp=""):
    return {"exp": exp, "r": r, "mu": mu, "sigma": sigma}


def save_video(name, kp=None, n_try=20, want_success=None, **s):
    env = make_env(rot_noise=s.get("r", 0.0), noise_mu=s.get("mu", 0.0), noise_sigma=s.get("sigma", 0.0))
    pi_h = HandEngineeredController(kp=kp) if kp is not None else HandEngineeredController()
    for ep in range(n_try):  # find an episode with the wanted outcome
        obs, info = env.reset(seed=ep)
        frames, done = [env.unwrapped.render()], False
        while not done:
            obs, r, term, trunc, info = env.step(pi_h(obs))
            frames.append(env.unwrapped.render())
            done = term or trunc
        if want_success is None or info["is_success"] == want_success:
            break
    path = Path("results/videos") / f"g3_{name}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=10)
    print(f"  video {path}: success {info['is_success']}, yaw L/R {info['yaw_left']:+.2f}/{info['yaw_right']:+.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="episodes per setting")
    ap.add_argument("--skip-gains", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with Pool(args.workers) as pool:
        if not args.skip_gains:
            print("== A. gain comparison (n=%d per cell)" % args.n)
            probes = [setting(exp="nominal"), setting(r=0.2, exp="rot 0.2"),
                      setting(mu=0.1, sigma=0.05, exp="bias 0.1"), setting(sigma=0.1, exp="noise 0.1")]
            for kp in (0.2, 0.3, 0.5, 1.0):
                rows = pool.map(run_setting, [(p, args.n, kp) for p in probes])
                print(f"-- kp = {kp}")
                table(rows, ["r", "mu", "sigma"])

        kp = config.load()["hand_controller"]["kp"]
        print(f"\n== B. evaluation of pi_H (kp = {kp}, n = {args.n} per setting)")
        groups = {"rotation (Fig. 4a)": [setting(r=r, exp="rot") for r in ROT],
                  "control noise, mu=0 (Fig. 4b)": [setting(sigma=s, exp="noise") for s in SIGMA],
                  "control bias, sigma=0.05 (Fig. 4c)": [setting(mu=m, sigma=0.05, exp="bias") for m in MU]}
        all_rows = []
        for title, sets in groups.items():
            rows = pool.map(run_setting, [(s, args.n, None) for s in sets])
            print(f"-- {title}")
            table(rows, ["r", "mu", "sigma"])
            all_rows += rows

    with open(OUT / "pi_h_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    print(f"wrote {OUT / 'pi_h_eval.csv'}")

    nominal = all_rows[0]
    worst_rot = [r for r in all_rows if r["exp"] == "rot"][-1]
    bias = [r for r in all_rows if r["exp"] == "bias"]
    checks = {"nominal success >= 90%": nominal["success"] >= 0.9,
              "success drops with rotation (r=0.3 < 60%)": worst_rot["success"] < 0.6,
              "return drops with bias (mu=0.2 < mu=0)": bias[-1]["return_mean"] < bias[0]["return_mean"]}
    print("\nG3 summary")
    for k, v in checks.items():
        print(f"  {k:45s}: {'PASS' if v else 'FAIL'}")

    if not args.no_video:
        print("\n== videos")
        save_video("pi_h_r0", r=0.0, want_success=True)
        save_video("pi_h_r0.3_fail", r=0.3, want_success=False)
        save_video("pi_h_r0.3_success", r=0.3, want_success=True)
        save_video("pi_h_bias0.2", mu=0.2, sigma=0.05)


if __name__ == "__main__":
    main()
