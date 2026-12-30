"""Train TD3 (only RL) or residual RL (TD3 + pi_H) on the block-insertion task; or TD3 on Pendulum.

    python scripts/train.py --algo residual --rot 0.2 --seed 0
    python scripts/train.py --algo rl --rot 0.2 --seed 0 --steps 100000
    python scripts/train.py --env pendulum --steps 30000          # sanity check of TD3 itself

Writes to results/runs/<name>/seed<k>/: config.json, progress.csv (one row per evaluation),
episodes.csv (every training episode), checkpoints/step_<n>.pt and final.pt (actor + critic).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml
import torch

from rrl import config
from rrl.algos import TD3, ReplayBuffer
from rrl.envs import make_env

EVAL_SEED0 = 10_000  # evaluation episodes use seeds 10000, 10001, ... (never used in training)


def build_env(args, cfg):
    if args.env == "pendulum":
        return gym.wrappers.RescaleAction(gym.make("Pendulum-v1"), -1.0, 1.0)
    return make_env(rot_noise=args.rot, noise_mu=args.mu, noise_sigma=args.sigma,
                    residual=args.algo == "residual", cfg=cfg,
                    residual_scale=cfg["train"].get("residual_scale", 1.0))


def evaluate(agent, env, n, is_block):
    rets, succ, fallen, dist, moved = [], [], [], [], []
    for i in range(n):
        obs, info = env.reset(seed=EVAL_SEED0 + i)
        ret, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(agent.act(obs))
            ret += r
            done = term or trunc
        rets.append(ret)
        if is_block:
            succ.append(info["is_success"])
            fallen.append(max(abs(info["tilt_left"]), abs(info["tilt_right"])) > np.radians(10))
            dist.append(info["dist"])
            moved.append(max(info["disp_left"], info["disp_right"]) > env.unwrapped.p["success_disp"])
    out = {"eval_return": np.mean(rets), "eval_return_std": np.std(rets)}
    if is_block:
        out.update(eval_success=np.mean(succ), eval_fallen=np.mean(fallen), eval_moved=np.mean(moved),
                   eval_dist=np.mean(dist))
    return out


def run_name(args):
    if args.env == "pendulum":
        return f"pendulum_td3{args.tag}"
    return f"{args.algo}_r{args.rot:g}_mu{args.mu:g}_sig{args.sigma:g}_lam{args.lam:g}{args.tag}"


def train(args):
    cfg = config.load()
    if args.lam is None:
        args.lam = cfg["env"]["reward_lambda"]
    cfg["env"]["reward_lambda"] = args.lam
    if args.obs_orient:
        cfg["env"]["obs_orientations"] = True
    for kv in args.set or []:  # generic config overrides, e.g. --set scene.gap=0.036
        key, val = kv.split("=", 1)
        d = cfg
        *path, last = key.split(".")
        for k in path:
            d = d[k]
        d[last] = yaml.safe_load(val)
    if args.bonus is not None:
        cfg["env"]["reward_bonus"] = args.bonus
    if args.expl_noise is not None:
        cfg["td3"]["expl_noise"] = args.expl_noise
    if args.target_noise is not None:
        cfg["td3"]["target_noise"] = args.target_noise
        cfg["td3"]["target_noise_clip"] = 2.5 * args.target_noise  # keep the TD3 ratio 0.2 : 0.5
    if args.kp is not None:
        cfg["hand_controller"]["kp"] = args.kp
    if args.actor_reg is not None:
        cfg["td3"]["actor_reg"] = args.actor_reg
    if args.lr is not None:
        cfg["td3"]["actor_lr"] = cfg["td3"]["critic_lr"] = args.lr
    if args.residual_scale is not None:
        cfg["train"]["residual_scale"] = args.residual_scale
    if args.start_xy is not None:
        cfg["env"]["start_offset_xy"] = args.start_xy
    if args.start_z is not None:
        cfg["env"]["start_offset_z"] = list(args.start_z)
    tcfg, acfg = cfg["train"], cfg["td3"]
    total = args.steps or tcfg["total_steps"]
    eval_every = args.eval_every or tcfg["eval_every"]
    eval_eps = args.eval_episodes or tcfg["eval_episodes"]
    is_block = args.env == "block"

    out = Path(args.out) if args.out else Path("results/runs") / run_name(args) / f"seed{args.seed}"
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "cfg": cfg}, indent=2))

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env, eval_env = build_env(args, cfg), build_env(args, cfg)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    agent = TD3(obs_dim, act_dim, acfg)
    buf = ReplayBuffer(obs_dim, act_dim, min(acfg["buffer_size"], total))
    if args.random_steps is not None:
        random_steps = args.random_steps
    else:
        random_steps = tcfg["random_steps"] if args.algo == "rl" else tcfg.get("residual_random_steps", 0)
    burn_in = args.burn_in if args.burn_in is not None else tcfg.get("residual_burn_in", 0)
    burn_in = burn_in if args.algo == "residual" else 0

    prog_f = open(out / "progress.csv", "w", newline="")
    ep_f = open(out / "episodes.csv", "w", newline="")
    prog_w, ep_w = None, csv.writer(ep_f)
    ep_w.writerow(["step", "return", "success"])
    recent = []

    def log_eval(step, t0):
        nonlocal prog_w
        row = {"step": step, "time_s": round(time.time() - t0, 1)}
        row.update(evaluate(agent, eval_env, eval_eps, is_block))
        row["train_return"] = np.mean([r for r, _ in recent[-20:]]) if recent else np.nan
        if is_block:
            row["train_success"] = np.mean([s for _, s in recent[-20:]]) if recent else np.nan
        row.update({k: agent.last.get(k, np.nan) for k in ("critic_loss", "actor_loss", "q_mean")})
        row["steps_per_s"] = round(step / max(1e-9, time.time() - t0), 1)
        if prog_w is None:
            prog_w = csv.DictWriter(prog_f, fieldnames=list(row))
            prog_w.writeheader()
        prog_w.writerow(row)
        prog_f.flush()
        msg = f"[{run_name(args)} s{args.seed}] step {step:7d}  eval return {row['eval_return']:8.3f}"
        if is_block:
            msg += (f"  success {row['eval_success']:4.0%}  fallen {row['eval_fallen']:4.0%}"
                    f"  moved {row['eval_moved']:4.0%}")
        print(msg + f"  ({row['steps_per_s']:.0f} steps/s)", flush=True)

    t0 = time.time()
    log_eval(0, t0)
    obs, _ = env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    ep_ret = 0.0
    for t in range(1, total + 1):
        if t <= random_steps:
            act = env.action_space.sample()
        else:
            act = agent.act(obs) + rng.normal(0.0, acfg["expl_noise"], act_dim)
            act = np.clip(act, -1.0, 1.0).astype(np.float32)
        next_obs, r, term, trunc, info = env.step(act)
        buf.add(obs, act, r, next_obs, float(term))  # time-limit truncation is not a terminal state
        obs, ep_ret = next_obs, ep_ret + r
        if term or trunc:
            succ = bool(info.get("is_success", False))
            recent.append((ep_ret, succ))
            ep_w.writerow([t, round(ep_ret, 4), int(succ)])
            obs, _ = env.reset()
            ep_ret = 0.0
        if t >= tcfg["learning_starts"]:
            for _ in range(tcfg["updates_per_step"]):
                agent.update(buf.sample(acfg["batch_size"], rng), update_actor=t > burn_in)
        if t % eval_every == 0:
            log_eval(t, t0)
        if t % tcfg["checkpoint_every"] == 0:
            torch.save(agent.state_dict(), out / "checkpoints" / f"step_{t}.pt")
    torch.save(agent.state_dict(), out / "final.pt")
    prog_f.close()
    ep_f.close()
    return out


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["block", "pendulum"], default="block")
    ap.add_argument("--algo", choices=["residual", "rl"], default="residual")
    ap.add_argument("--rot", type=float, default=0.0, help="rotation noise r (Sec. V-B)")
    ap.add_argument("--mu", type=float, default=0.0, help="control noise mean (eq. 8)")
    ap.add_argument("--sigma", type=float, default=0.0, help="control noise std (eq. 8)")
    ap.add_argument("--lam", type=float, default=None, help="reward lambda (default: config)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--eval-episodes", type=int, default=None)
    ap.add_argument("--burn-in", type=int, default=None,
                    help="residual RL: train only the critic for the first N steps (default: config)")
    ap.add_argument("--random-steps", type=int, default=None,
                    help="uniform random (residual) actions for the first N steps (default: config)")
    ap.add_argument("--expl-noise", type=float, default=None, help="std of the exploration noise on the action")
    ap.add_argument("--target-noise", type=float, default=None, help="std of TD3 target policy smoothing (clip = 2.5x)")
    ap.add_argument("--set", action="append", help="config override key.sub=value (YAML value), repeatable")
    ap.add_argument("--bonus", type=float, default=None, help="success bonus b per step (default: config)")
    ap.add_argument("--kp", type=float, default=None, help="gain of the hand-engineered controller pi_H")
    ap.add_argument("--actor-reg", type=float, default=None, help="L2 penalty on the actor's action")
    ap.add_argument("--lr", type=float, default=None, help="learning rate for both actor and critic")
    ap.add_argument("--residual-scale", type=float, default=None,
                    help="residual RL: executed = pi_H + scale * residual (default: config)")
    ap.add_argument("--obs-orient", action="store_true",
                    help="add each standing block's tilt and yaw to the observation")
    ap.add_argument("--start-xy", type=float, default=None, help="random start offset in x/y, +-m")
    ap.add_argument("--start-z", type=float, nargs=2, default=None, help="random start offset in z [lo hi] m")
    ap.add_argument("--tag", default="", help="suffix for the run name")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.env == "pendulum":
        args.algo = "rl"
    return args


if __name__ == "__main__":
    train(parse())
