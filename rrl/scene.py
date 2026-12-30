"""Helpers for loading and manipulating the block-insertion MuJoCo scene."""
from pathlib import Path

import mujoco
import numpy as np

from rrl import config

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SCENE_XML = ASSETS / "scene.xml"

ARM_JOINTS = [f"right_j{i}" for i in range(7)]
# Hand orientation with the fingers pointing down (180 deg about world y)
HAND_DOWN_QUAT = np.array([0.0, 0.0, 1.0, 0.0])
# Held block centre relative to the hand frame (must match 'grasp_weld' in scene.xml)
GRASP_OFFSET = np.array([0.0, 0.0, config.GRASP_OFFSET_Z])


def scene_path(cfg):
    """assets/scene.xml if it matches cfg, else a generated variant next to it (same asset paths)."""
    import hashlib
    from rrl.scene_builder import render_xml
    xml = render_xml(cfg)
    if SCENE_XML.exists() and SCENE_XML.read_text() == xml:
        return SCENE_XML
    path = ASSETS / f"scene_{hashlib.sha1(xml.encode()).hexdigest()[:8]}.xml"
    if not path.exists():
        tmp = path.with_suffix(f".{__import__('os').getpid()}.tmp")
        tmp.write_text(xml)
        tmp.replace(path)  # atomic, safe with parallel workers
    return path


def load(path=SCENE_XML):
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    return model, data


def reset_home(model, data):
    """Reset to the 'home' keyframe (arm above the gap, block in hand)."""
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)


def body_pose(model, data, name):
    bid = model.body(name).id
    return data.xpos[bid].copy(), data.xquat[bid].copy()


def place_held_block_in_hand(model, data):
    """Put the held block exactly where the grasp weld wants it."""
    hpos, hquat = body_pose(model, data, "hand")
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, hquat)
    adr = model.jnt_qposadr[model.joint("held_block").id]
    data.qpos[adr:adr + 3] = hpos + rot.reshape(3, 3) @ GRASP_OFFSET
    data.qpos[adr + 3:adr + 7] = hquat
    vadr = model.jnt_dofadr[model.joint("held_block").id]
    data.qvel[vadr:vadr + 6] = 0
    mujoco.mj_forward(model, data)


def slerp(q0, q1, a):
    """Spherical interpolation between unit quaternions (w, x, y, z)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


def tilt_angle(model, data, block):
    """Tilt of a standing block about the y axis (rad)."""
    return float(data.qpos[model.jnt_qposadr[model.joint(f"{block}_tilt").id]])
