"""Run the block-insertion simulation with pi_H alone, or with the trained Q2 / Q3 Residual RL (500K steps).

    # success rate over 20 episodes, no display needed
    ./docker/run.sh python scripts/run_policy.py --policy Q2 --seed 0 --episodes 20
    # watch it in a MuJoCo window (needs a display)
    ./docker/run.sh python scripts/run_policy.py --policy pih --view
    # write a video instead
    ./docker/run.sh env MUJOCO_GL=egl python scripts/run_policy.py --policy Q3 --video results/videos/q3.mp4 --episodes 5

--policy  pih | Q2 | Q3 | Q2rl | Q3rl (Only RL)
--seed    which of the 10 trained networks (0-9); pi_H has no network, the seed is ignored there
--step    which checkpoint (default 500000; 50000 ... 500000 every 50K)
--rot / --mu / --sigma   add the Fig. 4 disturbances at test time (default: none, as in training)
--ep-seed first episode seed (episode i uses ep_seed + i), so pi_H and Q2 / Q3 can be compared on the same starts
"""
import argparse, json, time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from rrl.algos import TD3
from rrl.envs import make_env

RUNS = {"Q2": "residual_r0_mu0_sig0_lam0.05_fig2q_Q2", "Q3": "residual_r0_mu0_sig0_lam0.05_fig2q_Q3",
        "Q2rl": "rl_r0_mu0_sig0_lam0.05_fig2q_Q2rl", "Q3rl": "rl_r0_mu0_sig0_lam0.05_fig2q_Q3rl", "pih": "residual_r0_mu0_sig0_lam0.05_fig2q_Q2"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=list(RUNS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--step", type=int, default=500000)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--ep-seed", type=int, default=10_000)
    ap.add_argument("--rot", type=float, default=0.0)
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--view", action="store_true", help="open the MuJoCo viewer (real time)")
    ap.add_argument("--video", default=None, help="write an mp4")
    a = ap.parse_args()

    run = Path("results/runs") / RUNS[a.policy] / f"seed{a.seed}"
    c = json.loads((run / "config.json").read_text()); cfg = c["cfg"]
    residual = c["args"]["algo"] == "residual"
    env = make_env(rot_noise=a.rot, noise_mu=a.mu, noise_sigma=a.sigma, residual=residual, cfg=cfg,
                   residual_scale=cfg["train"].get("residual_scale", 1.0))
    if a.policy == "pih":
        # pi_H alone = the residual env with a zero residual (same per-episode aim error as in training)
        policy, name = (lambda o: np.zeros(env.action_space.shape, np.float32)), "pi_H alone"
    else:
        ck = run / "checkpoints" / f"step_{a.step}.pt"
        agent = TD3(env.observation_space.shape[0], env.action_space.shape[0], cfg["td3"])
        agent.load_state_dict(torch.load(ck, weights_only=True))
        policy, name = agent.act, f"{a.policy} seed {a.seed} @ {a.step // 1000}K"
    print(f"{name} | r={a.rot} mu={a.mu} sigma={a.sigma}")

    viewer = None
    if a.view:
        import mujoco.viewer
        base = env.unwrapped
        viewer = mujoco.viewer.launch_passive(base.model, base.data)
        viewer.cam.lookat[:] = base.goal + np.array([0, 0, 0.05])
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.6, 90, -15
    frames, wins, rets = [], 0, []
    for i in range(a.episodes):
        obs, _ = env.reset(seed=a.ep_seed + i)
        done, ret, t = False, 0.0, 0
        if a.video: frames.append(env.unwrapped.render())
        while not done:
            t0 = time.time()
            obs, r, term, trunc, info = env.step(policy(obs))
            done, ret, t = term or trunc, ret + r, t + 1
            if a.video: frames.append(env.unwrapped.render())
            if viewer:
                if not viewer.is_running(): return
                viewer.sync(); time.sleep(max(0.0, 0.1 - (time.time() - t0)))
        wins += bool(info["is_success"]); rets.append(ret)
        if a.video: frames += [frames[-1]] * 10
        print(f"  episode {i} (seed {a.ep_seed + i}): {'success' if info['is_success'] else 'FAIL'}  steps {t}  return {ret:.2f}")
        if viewer: time.sleep(1.0)
    print(f"success {wins}/{a.episodes} = {wins / a.episodes:.0%}   mean return {np.mean(rets):.2f}")
    if a.video:
        Path(a.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(a.video, frames, fps=10); print("wrote", a.video)
    if viewer: viewer.close()


if __name__ == "__main__":
    main()
