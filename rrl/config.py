"""Load configs/base.yaml and derive scene geometry from it."""
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
GRASP_OFFSET_Z = 0.13  # held block centre along the hand z axis (fixed by the gripper geometry)
EE_SITE_OFFSET_Z = 0.10  # 'ee' site (finger tips) along the hand z axis (assets/sawyer/sawyer.xml)


def load(path=ROOT / "configs" / "base.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def scene_geometry(cfg):
    """Positions derived from the 'scene' section (all world frame, metres)."""
    s = cfg["scene"]
    cx, cy = s["task_center_xy"]
    sb, hb = s["standing_block"]["size"], s["held_block"]["size"]
    standing_z = s["platform_top"] + sb[2] / 2
    standing_top = s["platform_top"] + sb[2]
    offset = s["gap"] / 2 + sb[0] / 2
    goal_z = s["platform_top"] + s["goal_clearance"] + hb[2] / 2
    held_home_z = standing_top + s["home_clearance"] + hb[2] / 2
    return dict(
        block_left=np.array([cx - offset, cy, standing_z]),
        block_right=np.array([cx + offset, cy, standing_z]),
        standing_top=standing_top,
        goal=np.array([cx, cy, goal_z]),
        held_home=np.array([cx, cy, held_home_z]),
        hand_home=np.array([cx, cy, held_home_z + GRASP_OFFSET_Z]),
    )
