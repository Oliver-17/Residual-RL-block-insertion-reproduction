"""Hand-engineered controller pi_H(s_m) of eq. (5).

A Cartesian P controller that uses only the robot's own state (the end-effector position,
obs[0:3]); it knows where the goal is but nothing about the standing blocks. Two modes
(hand_controller.mode):

  direct    : move straight towards the goal in all three axes (a plain P controller).
  two_phase :
  1. Align:  while the held block is still above the standing blocks, move in x / y only until the
             end effector is within `align_tol` of the point above the goal.
  2. Insert: then move towards the goal in all three axes.

    u = clip(kp * (target - x_ee) / action_scale, -1, 1)

kp is the fraction of the remaining error corrected per control step (kp = 1: one-step dead-beat,
limited by the 2 cm/step action bound). With a constant control bias the P controller is left with a
steady-state error of mu * action_scale / kp, which with 1 mm clearance makes it hover or collide:
that is the weakness residual RL is meant to fix (Sec. V-C).

goal_error (NOT in the paper, added 2026-12-17): an uncalibrated controller. At every reset(rng) it
draws an offset U(-goal_error, goal_error) in x and y and aims at goal + offset for that episode. The
residual policy sees the true state but not the offset. 0 = off (no random numbers drawn).
"""
import numpy as np

from rrl import config


class HandEngineeredController:
    def __init__(self, cfg=None, **overrides):
        cfg = cfg or config.load()
        e, s = cfg["env"], cfg["scene"]
        h = {**cfg["hand_controller"], **overrides}
        self.kp, self.align_tol, safety_margin = h["kp"], h["align_tol"], h["safety_margin"]
        self.mode = h.get("mode", "two_phase")
        self.goal_error = float(h.get("goal_error", 0.0))
        self.offset = np.zeros(3)
        if self.mode not in ("two_phase", "direct"):
            raise ValueError(f"unknown hand_controller.mode {self.mode!r}")
        self.scale = e["action_scale"]
        self.pos_obs_scale = e["pos_obs_scale"]
        g = config.scene_geometry(cfg)
        # Targets for the 'ee' site, relative to the goal (= held-block centre when inserted)
        ee_above_block_centre = config.GRASP_OFFSET_Z - config.EE_SITE_OFFSET_Z
        self.ee_goal = np.array([0.0, 0.0, ee_above_block_centre])
        # The held block is clear of the standing blocks while the ee is above this height (rel. goal)
        held_half_z = s["held_block"]["size"][2] / 2
        self.clear_z = (g["standing_top"] + safety_margin + held_half_z + ee_above_block_centre) - g["goal"][2]

    def reset(self, rng):
        """New episode: draw this episode's goal-estimate offset (only if goal_error > 0)."""
        if self.goal_error > 0:
            self.offset[:2] = rng.uniform(-self.goal_error, self.goal_error, 2)

    def __call__(self, obs):
        ee = np.asarray(obs[:3]) / self.pos_obs_scale  # end-effector position relative to the goal
        err = self.ee_goal + self.offset - ee
        if self.mode == "two_phase" and ee[2] > self.clear_z and np.linalg.norm(err[:2]) > self.align_tol:
            err[2] = 0.0  # still above the blocks and not aligned: align first, do not descend
        return np.clip(self.kp * err / self.scale, -1.0, 1.0)
