"""Block-insertion task of "Residual RL for Robot Control" (arXiv 1812.03201), Sec. IV-A, as a Gymnasium env.

Action  (3): hand displacement in x, y, z, in [-1, 1] -> scaled by `action_scale` metres per step.
             Within one control step the mocap target moves linearly, so the hand moves smoothly.
Obs    (21): end-effector position (3), end-effector contact force (3) and torque (3),
             held-block position (3),
             left / right standing-block positions (3 + 3), goal position (3).
             [+4 with obs_orientations: tilt and yaw of each standing block]
             Positions are relative to the goal and scaled by `pos_obs_scale`; the goal itself is
             given in world coordinates (as in the paper it is part of the observation).
Reward:      r = -||x_g - x_t||_2 - lambda (|theta_l| + |theta_r|)            (eq. 6)
             (|theta| capped at pi/2)
             x_t: held-block position, x_g: goal, theta: tilt of the standing blocks about y.
Episode:     `horizon` steps (truncated at the end); with terminate_on_success it ends when the success test holds.
Success:     at the last step, ||x_g - x_t|| < success_dist and both |theta| < success_tilt.
Variation:   at every reset each standing block gets a yaw ~ U[-r, r] (r = rot_noise, Sec. V-B).
Start:       optionally the hand starts at a random offset from home (start_offset_xy, start_offset_z).
"""
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from rrl import config, scene


class BlockInsertEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, cfg=None, render_mode=None, render_size=(480, 640), **overrides):
        self.cfg = cfg = cfg or config.load()
        e = dict(cfg["env"])
        unknown = set(overrides) - set(e)
        if unknown:
            raise KeyError(f"unknown env options: {unknown}")
        e.update(overrides)
        self.p = e
        self.geom = config.scene_geometry(cfg)

        self.model, self.data = scene.load(scene.scene_path(cfg))
        m = self.model
        self.home_key = m.key("home").id
        self.bid = {n: m.body(n).id for n in ("hand", "held_block", "block_left", "block_right")}
        self.ee_site = m.site("ee").id
        self.tilt_adr = [m.jnt_qposadr[m.joint(f"{b}_tilt").id] for b in ("block_left", "block_right")]
        # End-effector geoms: contacts between these and anything else make up the F/T reading
        self.ee_geoms = {m.geom(g).id for g in ("held_block", "palm", "finger_l", "finger_r")}
        self.base_quat = {b: m.body_quat[self.bid[b]].copy() for b in ("block_left", "block_right")}
        self.goal = self.geom["goal"].copy()

        # Workspace limits for the hand (mocap) target
        c = np.array(cfg["scene"]["task_center_xy"])
        hw = np.array(e["workspace_halfwidth"])
        hand_goal_z = self.goal[2] + config.GRASP_OFFSET_Z
        zlo, zhi = e["workspace_z_margin"]
        self.ws_low = np.array([*(c - hw), hand_goal_z - zlo])
        self.ws_high = np.array([*(c + hw), self.geom["hand_home"][2] + zhi])
        # Keep-out walls around the standing blocks: while the held block's bottom is below the blocks' top,
        # the hand (= held block centre) must stay within task centre +- keepout_halfwidth in x/y
        kh = e.get("keepout_halfwidth")
        self.keepout = None if kh is None else (c - np.array(kh), c + np.array(kh))
        self.hand_floor = (self.geom["standing_top"] + cfg["scene"]["held_block"]["size"][2] / 2
                           + config.GRASP_OFFSET_Z)  # hand height at which the held block's bottom = blocks' top

        n_obs = 21 + (4 if e["obs_orientations"] else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float64)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)

        self.render_mode = render_mode
        self._renderer = None
        self._render_size = render_size
        self._t = 0
        self.yaw = np.zeros(2)

    # ------------------------------------------------------------------ core API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        r = self.p["rot_noise"] if not options or "rot_noise" not in options else options["rot_noise"]
        self.yaw = self.np_random.uniform(-r, r, size=2) if r > 0 else np.zeros(2)
        # NOT in paper's sim (added 2026-12-29, sim stand-in of the real-world Fig. 3, Sec. VI-B): each standing block
        # independently gets one yaw from a finite set (paper: straight / +20 deg / -20 deg);
        # options["yaw"] (scalar = both, or [left, right]) fixes it for eval.
        choices = self.p.get("rot_choices")
        if options and "yaw" in options:
            self.yaw = np.broadcast_to(np.asarray(options["yaw"], dtype=float), (2,)).copy()
        elif choices:
            self.yaw = self.np_random.choice(np.asarray(choices, dtype=float), size=2)
        for b, yaw in zip(("block_left", "block_right"), self.yaw):
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), self.base_quat[b])
            self.model.body_quat[self.bid[b]] = q
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key)
        mujoco.mj_forward(self.model, self.data)
        self._random_start()
        self.block0 = self._block_xy()  # "original positions" X_g of the standing blocks (eq. 7)
        self._wrench = np.zeros(6)
        self._t = 0
        return self._obs(), self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        start = self.data.mocap_pos[0].copy()
        target = np.clip(start + a * self.p["action_scale"], self.ws_low, self.ws_high)
        if self.keepout is not None:
            lo, hi = self.keepout
            if start[2] < self.hand_floor:          # already low (inside the walls): cannot leave sideways
                target[:2] = np.clip(target[:2], lo, hi)
            elif np.any(target[:2] < lo) or np.any(target[:2] > hi):   # outside the walls: cannot go below the top
                target[2] = max(target[2], self.hand_floor)
        n = self.p["frame_skip"]
        wrench = np.zeros(6)
        for i in range(1, n + 1):
            self.data.mocap_pos[0] = start + (target - start) * (i / n)
            mujoco.mj_step(self.model, self.data)
            if self.data.ncon:
                wrench += self.ft()
        self._wrench = wrench / n  # F/T reading averaged over the control step (catches short impacts)
        self._t += 1

        dist, tilts = self._dist(), self._tilts()
        # |theta| is capped at 90 deg: a block that rolled off counts as fallen, not as many turns
        reward = -dist - self.p["reward_lambda"] * float(np.minimum(np.abs(tilts), np.pi / 2).sum())
        # eq. (7): -mu * ||X_g - X_t||, the standing blocks' horizontal displacement from where they started
        # (capped at 10 cm like the tilt cap: a block pushed off the platform counts as moved, not as how far it slid)
        reward -= self.p["reward_mu"] * min(float(np.linalg.norm(self._block_xy() - self.block0)), 0.1)
        info = self._info()
        # success bonus (not in the paper): + b every step the success test holds (see configs/base.yaml)
        reward += self.p.get("reward_bonus", 0.0) * float(info["is_success"])
        # terminate_on_success (not in the paper, added 2026-12-26): the episode ends the step the success test
        # holds, so the bonus above is paid once and the value of success stays bounded (no bootstrap past it)
        terminated = bool(self.p.get("terminate_on_success", False) and info["is_success"])
        truncated = self._t >= self.p["horizon"] and not terminated
        return self._obs(), reward, terminated, truncated, info

    def _random_start(self):
        """Move the hand from home to a random start above the blocks (start_offset_xy / _z)."""
        xy = self.p.get("start_offset_xy", 0.0)
        zlo, zhi = self.p.get("start_offset_z", [0.0, 0.0])
        if xy == 0 and zlo == 0 and zhi == 0:
            return
        off = np.array([*self.np_random.uniform(-xy, xy, 2), self.np_random.uniform(zlo, zhi)])
        start, target = self.data.mocap_pos[0].copy(), self.data.mocap_pos[0] + off
        n = 250
        for i in range(1, n + 1):  # move smoothly, then let the arm settle
            self.data.mocap_pos[0] = start + off * (i / n)
            mujoco.mj_step(self.model, self.data)
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        self.data.mocap_pos[0] = target

    # ------------------------------------------------------------------ helpers
    def _dist(self):
        return float(np.linalg.norm(self.goal - self.data.xpos[self.bid["held_block"]]))

    def ft(self):
        """Contact wrench on the end effector (gripper + held block), world frame.

        Force (N) and torque (N m) about the 'ee' site, summed over all contacts between the
        end-effector geoms and the rest of the scene. This is an idealised wrist F/T sensor:
        it sees contacts only, not the inertial and gravity load of the gripper.
        """
        d = self.data
        p_ee = d.site_xpos[self.ee_site]
        wrench, f6 = np.zeros(6), np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            in1, in2 = c.geom1 in self.ee_geoms, c.geom2 in self.ee_geoms
            if in1 == in2:
                continue
            mujoco.mj_contactForce(self.model, d, i, f6)
            f = c.frame.reshape(3, 3).T @ f6[:3]  # force on geom2, world frame
            if in1:
                f = -f
            wrench[:3] += f
            wrench[3:] += np.cross(c.pos - p_ee, f)
        return wrench

    def _block_xy(self):
        """Horizontal positions of both standing blocks, stacked [xl, yl, xr, yr]."""
        return np.concatenate([self.data.xpos[self.bid[b]][:2] for b in ("block_left", "block_right")])

    def _disp(self):
        """Horizontal displacement of each standing block from its start [m]."""
        d = (self._block_xy() - self.block0).reshape(2, 2)
        return np.linalg.norm(d, axis=1)

    def _tilts(self):
        return np.array([self.data.qpos[a] for a in self.tilt_adr])

    def _obs(self):
        d, s = self.data, self.p["pos_obs_scale"]
        rel = lambda x: (x - self.goal) * s
        fs = self.p["force_obs_scale"]
        ft = self._wrench
        force = np.clip(ft[:3] * fs, -1, 1)
        torque = np.clip(ft[3:] * fs * 10, -1, 1)
        parts = [rel(d.site_xpos[self.ee_site]), force, torque,
                 rel(d.xpos[self.bid["held_block"]]),
                 rel(d.xpos[self.bid["block_left"]]), rel(d.xpos[self.bid["block_right"]]),
                 self.goal]
        if self.p["obs_orientations"]:
            parts.append(np.concatenate([self._tilts(), self.yaw]))
        return np.concatenate(parts)

    def _info(self):
        dist, tilts, disp = self._dist(), self._tilts(), self._disp()
        ok = (dist < self.p["success_dist"] and bool(np.all(np.abs(tilts) < self.p["success_tilt"]))
              and bool(np.all(disp < self.p["success_disp"])))
        return {"dist": dist, "tilt_left": float(tilts[0]), "tilt_right": float(tilts[1]),
                "yaw_left": float(self.yaw[0]), "yaw_right": float(self.yaw[1]),
                "disp_left": float(disp[0]), "disp_right": float(disp[1]),
                "is_success": ok, "hand_pos": self.data.mocap_pos[0].copy()}

    # ------------------------------------------------------------------ rendering
    def render(self, camera=None):
        if self._renderer is None:
            h, w = self._render_size
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
        if camera is None:
            camera = mujoco.MjvCamera()
            camera.lookat[:] = [self.goal[0], self.goal[1], self.goal[2] + 0.05]
            camera.distance, camera.azimuth, camera.elevation = 0.5, 90, -15
        self._renderer.update_scene(self.data, camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
