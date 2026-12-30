"""Render close-ups of the standing blocks for several chamfer sizes and tile them.

    MUJOCO_GL=egl python scripts/render_chamfer.py
"""
import copy
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rrl import config, scene

import sys
import math
FULL = len(sys.argv) > 1 and sys.argv[1] in ('full', 'same')
SAME = len(sys.argv) > 1 and sys.argv[1] == 'same'
CHAMFERS = [[0.03, d] for d in ((0.005, 0.008, 0.012, 0.017, 0.025) if SAME else (0.003, 0.005, 0.008, 0.012, 0.017))] if FULL else [0.0, 0.003, 0.005, 0.01]
VIEWS = [("profile", [0.70, 0.0, 0.86], 0.30, 90, 0), ("zoom", [0.70, 0.0, 0.88], 0.11, 90, 0), ("3/4", [0.70, 0.0, 0.86], 0.34, 125, -30)][:2 if FULL else 3]

base = config.load()
rows = []
for name, lookat, dist, az, el in VIEWS:
    tiles = []
    for c in CHAMFERS:
        cfg = copy.deepcopy(base)
        cfg["scene"]["standing_block"]["chamfer"] = c
        cfg["scene"]["standing_block"]["chamfer_direction"] = "same" if SAME else "mirrored"
        model, data = scene.load(scene.scene_path(cfg))
        scene.reset_home(model, data)
        mujoco.mj_forward(model, data)
        r = mujoco.Renderer(model, height=480, width=480)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        r.update_scene(data, cam)
        img = Image.fromarray(r.render())
        r.close()
        d = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=28)
        if FULL:
            label = f"drop {c[1]*1000:.0f} mm ({math.degrees(math.atan(c[1]/0.03)):.0f} deg)"
        else:
            label = f"chamfer {c*1000:.0f} mm" + ("  (current)" if c == 0.01 else "")
        d.rectangle([0, 0, 480, 40], fill=(0, 0, 0))
        d.text((10, 5), label if FULL else f"{label} | {name}", fill=(255, 255, 255), font=font)
        tiles.append(np.asarray(img))
    rows.append(np.concatenate(tiles, axis=1))
out = "results/snapshots/" + ("slope_same_compare.png" if SAME else "slope_compare.png" if FULL else "chamfer_compare.png")
imageio.imwrite(out, np.concatenate(rows, axis=0))
print("wrote", out)
