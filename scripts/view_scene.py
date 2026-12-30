"""Interactive viewer for the block-insertion scene.

    python scripts/view_scene.py

Keyboard (in addition to the MuJoCo viewer's own shortcuts):
    Arrow keys          move the hand in x / y (5 mm per press)
    Page Up / Page Down move the hand up / down (5 mm per press)
    Insert              switch grasp mode: weld (block glued in hand) <-> friction (fingers squeeze)
    Delete              open / close the fingers (drops the block in friction mode)
    Home                reset to the home keyframe

Mouse: double-click a body to select it, then Ctrl + right-drag to push it.
Toggle contact points / forces with the viewer's Rendering panel (or keys C / F).
"""
import time

import mujoco
import mujoco.viewer
import numpy as np

from rrl import scene

STEP = 0.005
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_HOME, KEY_INSERT, KEY_DELETE = 266, 267, 268, 260, 261

FINGER_CLOSED, FINGER_SQUEEZE, FINGER_OPEN = 0.0, -0.003, 0.02


def main():
    model, data = scene.load()
    scene.reset_home(model, data)
    grasp = model.equality("grasp_weld").id
    state = {"open": False, "weld": True, "reset": False}

    def finger_target():
        if state["open"]:
            return FINGER_OPEN
        return FINGER_CLOSED if state["weld"] else FINGER_SQUEEZE

    def on_key(key):
        d = {KEY_UP: (STEP, 0, 0), KEY_DOWN: (-STEP, 0, 0),
             KEY_LEFT: (0, STEP, 0), KEY_RIGHT: (0, -STEP, 0),
             KEY_PAGE_UP: (0, 0, STEP), KEY_PAGE_DOWN: (0, 0, -STEP)}.get(key)
        if d is not None:
            data.mocap_pos[0] += np.array(d)
        elif key == KEY_INSERT:
            state["weld"] = not state["weld"]
            print("grasp mode:", "weld" if state["weld"] else "friction")
        elif key == KEY_DELETE:
            state["open"] = not state["open"]
            print("fingers:", "open" if state["open"] else "closed")
        elif key == KEY_HOME:
            state.update(open=False, weld=True, reset=True)

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.cam.lookat[:] = [0.70, 0.0, 0.85]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.9, 90, -15
        while viewer.is_running():
            t0 = time.time()
            with viewer.lock():
                if state["reset"]:
                    scene.reset_home(model, data)
                    state["reset"] = False
                data.eq_active[grasp] = int(state["weld"] and not state["open"])
                data.ctrl[:] = finger_target()
                for _ in range(10):  # 20 ms of physics per frame
                    mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, 0.02 - (time.time() - t0)))


if __name__ == "__main__":
    main()
