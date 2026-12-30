"""Watch a trained policy, or record it next to pi_H.

    # live viewer (real-time), episodes keep coming until the window is closed
    python scripts/play.py results/runs/residual_r0.2_mu0_sig0_lam0.05_pilot/seed0/final.pt

    # side-by-side video: pi_H (left) vs the trained policy (right), same initial states
    MUJOCO_GL=egl python scripts/play.py <checkpoint> --video results/videos/compare.mp4 --episodes 5

The run's config.json (next to the checkpoint, or one folder up) gives the algorithm and the noise
settings; --rot / --mu / --sigma override them.
"""
import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from rrl.algos import TD3
from rrl.controllers import HandEngineeredController
from rrl.envs import make_env


def load_run(ckpt):
    ckpt = Path(ckpt)
    for d in (ckpt.parent, ckpt.parent.parent):
        if (d / "config.json").exists():
            return json.loads((d / "config.json").read_text())
    raise FileNotFoundError("config.json not found next to the checkpoint")


def label(img, text):
    """Burn a simple dark title bar into the image (no font dependency)."""
    img = img.copy()
    img[:28] = (img[:28] * 0.3).astype(img.dtype)
    return img, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--video", default=None, help="write an mp4 instead of opening the viewer")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=10_000)
    ap.add_argument("--rot", type=float, default=None)
    ap.add_argument("--mu", type=float, default=None)
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--seeds", default=None, help="comma-separated episode seeds (overrides --seed0/--episodes)")
    ap.add_argument("--yaw", default=None, help='fixed block yaws in deg per episode, e.g. "20,0;0,-20" (cycled)')
    ap.add_argument("--top", action="store_true", help="add a top-down view under the side view")
    args = ap.parse_args()

    run = load_run(args.checkpoint)
    ra, cfg = run["args"], run["cfg"]
    rot = ra["rot"] if args.rot is None else args.rot
    mu = ra["mu"] if args.mu is None else args.mu
    sigma = ra["sigma"] if args.sigma is None else args.sigma
    residual = ra["algo"] == "residual"

    env = make_env(rot_noise=rot, noise_mu=mu, noise_sigma=sigma, residual=residual, cfg=cfg,
                   residual_scale=cfg["train"].get("residual_scale", 1.0))
    agent = TD3(env.observation_space.shape[0], env.action_space.shape[0], cfg["td3"])
    agent.load_state_dict(torch.load(args.checkpoint, weights_only=True))
    print(f"{ra['algo']} policy | r={rot} mu={mu} sigma={sigma} | {args.checkpoint}")

    if args.video:
        # pi_H alone = residual env with a zero residual, so its per-episode goal error (goal_error) is drawn
        # exactly as in training / evaluation (same seed -> same error as the policy's episode)
        base_env = make_env(rot_noise=rot, noise_mu=mu, noise_sigma=sigma, residual=True, cfg=cfg)
        pi_h = lambda o: np.zeros(3, dtype=np.float32)
        import mujoco
        seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else [args.seed0 + i for i in range(args.episodes)]
        yaws = [tuple(float(v) for v in y.split(",")) for y in args.yaw.split(";")] if args.yaw else None

        def shot(e):
            img = e.unwrapped.render()
            if not args.top:
                return img
            cam = mujoco.MjvCamera()
            g = e.unwrapped.goal
            cam.lookat[:] = [g[0], g[1], g[2]]
            cam.distance, cam.azimuth, cam.elevation = 0.32, 90, -89
            opt = mujoco.MjvOption()
            opt.geomgroup[2] = opt.geomgroup[3] = 0        # hide the robot so the blocks are visible from above
            opt.sitegroup[:] = 0                           # and the hand-target marker
            rd = e.unwrapped._renderer
            rd.update_scene(e.unwrapped.data, cam, scene_option=opt)
            return np.concatenate([img, rd.render()], axis=0)

        frames = []
        for ep, seed in enumerate(seeds):
            outs = []
            opts = {"yaw": np.deg2rad(yaws[ep % len(yaws)])} if yaws else None
            for e, pol in ((base_env, pi_h), (env, agent.act)):
                obs, _ = e.reset(seed=seed, options=opts)
                fr, done = [shot(e)], False
                while not done:
                    obs, r, term, trunc, info = e.step(pol(obs))
                    fr.append(shot(e))
                    done = term or trunc
                outs.append((fr, info["is_success"]))
            print(f"  episode {ep} (seed {seed}, yaw {yaws[ep % len(yaws)] if yaws else '-'}): pi_H {'success' if outs[0][1] else 'FAIL'} | "
                  f"{ra['algo']} {'success' if outs[1][1] else 'FAIL'}")
            n = max(len(outs[0][0]), len(outs[1][0]))     # episodes can end early (terminate_on_success):
            left, right = (o[0] + [o[0][-1]] * (n - len(o[0])) for o in outs)   # hold the last frame
            for fl, fr_ in zip(left, right):
                bar = np.full((fl.shape[0], 6, 3), 255, np.uint8)
                frames.append(np.concatenate([fl, bar, fr_], axis=1))
            frames += [frames[-1]] * 10  # pause on the final state
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, frames, fps=10)
        print(f"wrote {args.video}  (left: pi_H alone, right: {ra['algo']})")
        return

    import mujoco
    import mujoco.viewer
    base = env.unwrapped
    with mujoco.viewer.launch_passive(base.model, base.data) as viewer:
        viewer.cam.lookat[:] = base.goal + np.array([0, 0, 0.05])
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.6, 90, -15
        ep = 0
        while viewer.is_running():
            obs, _ = env.reset(seed=args.seed0 + ep)
            done = False
            while not done and viewer.is_running():
                t0 = time.time()
                obs, r, term, trunc, info = env.step(agent.act(obs))
                done = term or trunc
                viewer.sync()
                time.sleep(max(0.0, 0.1 - (time.time() - t0)))
            print(f"  episode {ep}: {'success' if info['is_success'] else 'FAIL'}")
            ep += 1
            time.sleep(1.0)


if __name__ == "__main__":
    main()
