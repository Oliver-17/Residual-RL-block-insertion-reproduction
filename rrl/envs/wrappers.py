"""Wrappers used in the experiments."""
import gymnasium as gym
import numpy as np


class ControlNoise(gym.ActionWrapper):
    """Eq. (8): u'_t = u_t + N(mu, sigma^2), added to the executed action at every step (Sec. V-C).

    The noise is in normalised action units (1.0 = `action_scale` metres) and is added to every
    axis. Place this wrapper *inside* the residual wrapper so that the noise acts on the sum
    pi_H + pi_theta, i.e. on the controller output that is sent to the robot.
    """

    def __init__(self, env, mu=0.0, sigma=0.0):
        super().__init__(env)
        self.mu, self.sigma = float(mu), float(sigma)

    def action(self, action):
        if self.mu == 0.0 and self.sigma == 0.0:
            return action
        noise = self.np_random.normal(self.mu, self.sigma, size=np.shape(action))
        return np.asarray(action, dtype=np.float64) + noise


class Residual(gym.Wrapper):
    """Residual RL, Algorithm 1 lines 5-8: the agent outputs u_t = pi_theta(s_t) (+ exploration noise);
    the robot executes u'_t = u_t + pi_H(s_t). From the agent's point of view pi_H is part of the
    environment, so the replay buffer stores the residual u_t and TD3 needs no change.
    """

    def __init__(self, env, controller, scale=1.0):
        super().__init__(env)
        self.controller = controller
        self.scale = float(scale)  # executed = pi_H + scale * residual
        self._obs = None

    def reset(self, **kwargs):
        self._obs, info = self.env.reset(**kwargs)
        if hasattr(self.controller, "reset"):
            self.controller.reset(self.np_random)  # e.g. pi_H's per-episode goal-estimate error
        return self._obs, info

    def step(self, residual):
        base = self.controller(self._obs)
        executed = np.clip(self.scale * np.asarray(residual, dtype=np.float64) + base, -1.0, 1.0)
        self._obs, r, term, trunc, info = self.env.step(executed)
        info = {**info, "pi_h_action": base, "executed_action": executed}
        return self._obs, r, term, trunc, info
