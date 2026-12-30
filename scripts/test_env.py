"""Gate G2: checks of the Gymnasium environment.

    MUJOCO_GL=egl python scripts/test_env.py

1. Gymnasium's env_checker (API conformance).
2. Determinism: same seed -> same trajectory.
3. Random policy: no NaN, observation ranges, return statistics, speed.
4. 'Straight down' probe policy under rotation noise r (a preview of how a naive controller fares;
   the real hand-engineered controller comes in Phase 3).
5. Control-noise wrapper (eq. 8): empirical mean / std of the injected noise, effect of a bias.
6. Videos of a few episodes in results/videos/.
"""
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from gymnasium.utils.env_checker import check_env

from rrl import config
from rrl.envs import BlockInsertEnv, ControlNoise, make_env

VIDEO_DIR = Path("results/videos")


def straight_down(env):
    """Probe policy: P-control of the hand towards the point above the goal, then down to the goal."""
    base = env.unwrapped
    target = base.goal + np.array([0, 0, config.GRASP_OFFSET_Z])
    return lambda obs: np.clip((target - base.data.mocap_pos[0]) / base.p["action_scale"], -1, 1)


def rollout(env, policy, seed=None, frames=None):
    obs, info = env.reset(seed=seed)
    ret, done = 0.0, False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        ret += r
        done = term or trunc
        if frames is not None:
            frames.append(env.unwrapped.render())
    return ret, info, obs


def check_api():
    env = BlockInsertEnv()
    check_env(env, skip_render_check=True)
    print("[1] gymnasium env_checker: PASS")
    return True


def check_determinism():
    trajs = []
    for _ in range(2):
        env = BlockInsertEnv(rot_noise=0.2)
        env.action_space.seed(123)
        obs, _ = env.reset(seed=7)
        traj = [obs]
        for _ in range(30):
            obs, *_ = env.step(env.action_space.sample())
            traj.append(obs)
        trajs.append(np.array(traj))
    ok = np.allclose(trajs[0], trajs[1])
    print(f"[2] determinism (same seed twice): {'PASS' if ok else 'FAIL'}")
    return ok


def check_random(n=100):
    env = BlockInsertEnv()
    env.action_space.seed(0)
    rets, succ, fallen, obs_all = [], [], 0, []
    t0, steps = time.time(), 0
    for ep in range(n):
        obs, _ = env.reset(seed=ep)
        ret, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            obs_all.append(obs)
            ret += r
            steps += 1
            done = term or trunc
        rets.append(ret)
        succ.append(info["is_success"])
        fallen += max(abs(info["tilt_left"]), abs(info["tilt_right"])) > np.radians(30)
    obs_all = np.array(obs_all)
    finite = np.isfinite(obs_all).all() and np.isfinite(rets).all()
    print(f"[3] random policy, {n} episodes: return {np.mean(rets):.2f} +- {np.std(rets):.2f} "
          f"(min {np.min(rets):.2f}, max {np.max(rets):.2f}), success {np.mean(succ):.0%}, "
          f"episodes with a block knocked over {fallen}")
    print(f"    speed {steps / (time.time() - t0):.0f} steps/s | all finite: {finite}")
    print(f"    observation range per dim: min {np.round(obs_all.min(0), 2)}")
    print(f"                               max {np.round(obs_all.max(0), 2)}")
    return finite


def check_rotation_noise(n=50):
    print("[4] 'straight down' probe vs rotation noise r (Sec. V-B):")
    print("      r    success   mean return   mean |yaw|   max |yaw|")
    rows = []
    for r in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
        env = BlockInsertEnv(rot_noise=r)
        pol = straight_down(env)
        res = [rollout(env, pol, seed=i) for i in range(n)]
        yaws = np.array([[i["yaw_left"], i["yaw_right"]] for _, i, _ in res])
        ok = np.mean([i["is_success"] for _, i, _ in res])
        print(f"   {r:5.2f}   {ok:6.0%}   {np.mean([x for x, _, _ in res]):10.3f}"
              f"   {np.abs(yaws).mean():9.3f}   {np.abs(yaws).max():8.3f}")
        rows.append((r, ok, np.abs(yaws).max()))
    yaw_ok = all(m <= r + 1e-9 for r, _, m in rows)
    print(f"    yaw within [-r, r]: {'PASS' if yaw_ok else 'FAIL'}")
    return yaw_ok


def check_control_noise():
    env = ControlNoise(BlockInsertEnv(), mu=0.1, sigma=0.05)
    env.reset(seed=0)
    samples = np.array([env.action(np.zeros(3)) for _ in range(20000)])
    ok = abs(samples.mean() - 0.1) < 0.005 and abs(samples.std() - 0.05) < 0.005
    print(f"[5] control noise mu=0.1 sigma=0.05: empirical mean {samples.mean():.4f}, "
          f"std {samples.std():.4f}: {'PASS' if ok else 'FAIL'}")
    print("    'straight down' probe with biased control (sigma=0.05):")
    for mu in (0.0, 0.05, 0.1, 0.15, 0.2):
        env = make_env(noise_mu=mu, noise_sigma=0.05)
        pol = straight_down(env)
        res = [rollout(env, pol, seed=i) for i in range(20)]
        print(f"      mu={mu:.2f}: success {np.mean([i['is_success'] for _, i, _ in res]):4.0%}, "
              f"mean return {np.mean([x for x, _, _ in res]):.3f}, "
              f"mean final dist {np.mean([i['dist'] for _, i, _ in res]) * 100:.1f} cm")
    return ok


def save_videos():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    cases = [("random_r0", BlockInsertEnv(), None, 0),
             ("straight_down_r0", BlockInsertEnv(), "probe", 0),
             ("straight_down_r0.3", BlockInsertEnv(rot_noise=0.3), "probe", 3)]
    for name, env, kind, seed in cases:
        env.action_space.seed(seed)
        pol = straight_down(env) if kind == "probe" else (lambda o, e=env: e.action_space.sample())
        frames = [None]
        obs, _ = env.reset(seed=seed)
        frames = [env.render()]
        ret, info, _ = rollout(env, pol, seed=seed, frames=frames)
        path = VIDEO_DIR / f"g2_{name}.mp4"
        imageio.mimsave(path, frames, fps=10)
        print(f"[6] video {path}: return {ret:.2f}, success {info['is_success']}, "
              f"yaw L/R {info['yaw_left']:+.2f}/{info['yaw_right']:+.2f}")
        env.close()


def main():
    results = {"api": check_api(), "determinism": check_determinism(), "random": check_random(),
               "rotation noise": check_rotation_noise(), "control noise": check_control_noise()}
    save_videos()
    print("\nG2 summary")
    for k, v in results.items():
        print(f"  {k:15s}: {'PASS' if v else 'FAIL'}")


if __name__ == "__main__":
    main()
