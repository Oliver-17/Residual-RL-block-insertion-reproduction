"""Render PNG snapshots of the home state from a few viewpoints (no display needed).

    MUJOCO_GL=egl python scripts/render_snapshot.py [out_dir]
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from rrl import scene

VIEWS = {  # name: (lookat, distance, azimuth, elevation)
    "overview": ([0.45, 0.0, 0.9], 2.2, 140, -20),
    "front": ([0.70, 0.0, 0.88], 0.45, 0, -10),
    "side": ([0.70, 0.0, 0.88], 0.45, 90, -10),
}


def render_views(model, data, out_dir, prefix="", w=960, h=720):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=h, width=w)
    cam = mujoco.MjvCamera()
    paths = []
    for name, (lookat, dist, az, el) in VIEWS.items():
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        renderer.update_scene(data, cam)
        p = out_dir / f"{prefix}{name}.png"
        imageio.imwrite(p, renderer.render())
        paths.append(p)
    renderer.close()
    return paths


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "results/snapshots"
    model, data = scene.load()
    scene.reset_home(model, data)
    for _ in range(500):  # 1 s of physics: everything should stay put
        mujoco.mj_step(model, data)
    for p in render_views(model, data, out):
        print("wrote", p)
