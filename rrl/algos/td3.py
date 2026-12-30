"""Twin Delayed DDPG (Fujimoto et al. 2018), with rlkit's default hyperparameters.

Critic update (every step):
    u'  = clip(pi_target(s') + clip(N(0, target_noise), +-c), -1, 1)      # target policy smoothing
    y   = r + gamma (1 - done) min(Q1_target(s', u'), Q2_target(s', u'))   # twin: take the minimum
    L_Q = (Q1(s, u) - y)^2 + (Q2(s, u) - y)^2                               # Bellman, eq. (3)
Actor update (every `policy_delay` steps):                                  # delayed
    L_pi = -Q1(s, pi(s))     -> the gradient dQ/du flows back into the actor's weights
    targets <- tau * online + (1 - tau) * targets
update(..., update_actor=False) trains only the critic (burn-in, used for residual RL).
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from rrl.algos.networks import Actor, Critic


class TD3:
    def __init__(self, obs_dim, act_dim, cfg):
        c = cfg
        self.actor = Actor(obs_dim, act_dim, c["hidden"], c["actor_last_layer_init"])
        self.critic = Critic(obs_dim, act_dim, c["hidden"])
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_reg = float(c.get("actor_reg", 0.0))
        # q_clip [lo, hi] (not in TD3, added 2026-12-27): clip the Bellman target y to the range the return can
        # actually take (from the reward bounds), so an over-/under-estimating critic cannot feed on itself
        self.q_clip = c.get("q_clip")
        # critic_loss: "mse" (TD3) or "huber" (smooth L1, delta 1: errors above 1 pull with constant force)
        self.critic_loss_fn = {"mse": F.mse_loss, "huber": F.smooth_l1_loss}[c.get("critic_loss", "mse")]
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=c["actor_lr"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=c["critic_lr"])
        self.gamma, self.tau = c["discount"], c["tau"]
        self.policy_delay = c["policy_delay"]
        self.target_noise, self.target_noise_clip = c["target_noise"], c["target_noise_clip"]
        self.n_updates = 0
        self.last = {}

    @torch.no_grad()
    def act(self, obs):
        return self.actor(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy()

    def update(self, batch, update_actor=True):
        obs, act, rew, next_obs, done = batch

        with torch.no_grad():
            noise = (torch.randn_like(act) * self.target_noise).clamp(-self.target_noise_clip, self.target_noise_clip)
            next_act = (self.actor_target(next_obs) + noise).clamp(-1.0, 1.0)
            q1_t, q2_t = self.critic_target(next_obs, next_act)
            y = rew + self.gamma * (1.0 - done) * torch.min(q1_t, q2_t)
            if self.q_clip is not None:
                y = y.clamp(float(self.q_clip[0]), float(self.q_clip[1]))

        q1, q2 = self.critic(obs, act)
        critic_loss = self.critic_loss_fn(q1, y) + self.critic_loss_fn(q2, y)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        self.n_updates += 1
        self.last.update(critic_loss=critic_loss.item(), q_mean=q1.mean().item())

        if self.n_updates % self.policy_delay == 0:
            if update_actor:
                a_pi = self.actor(obs)
                actor_loss = -self.critic.q1_only(obs, a_pi).mean()
                if self.actor_reg > 0:  # keeps the (residual) action near zero, where the data is
                    actor_loss = actor_loss + self.actor_reg * (a_pi ** 2).mean()
                self.actor_opt.zero_grad()
                actor_loss.backward()
                self.actor_opt.step()
                self.last["actor_loss"] = actor_loss.item()
            with torch.no_grad():  # targets track the online nets also during burn-in
                for net, tgt in ((self.actor, self.actor_target), (self.critic, self.critic_target)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.mul_(1.0 - self.tau).add_(self.tau * p)

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"])
        if "critic" in sd:
            self.critic.load_state_dict(sd["critic"])
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
