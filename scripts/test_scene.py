"""Gate G1: physical sanity checks of the scene.

    MUJOCO_GL=egl python scripts/test_scene.py

1. Rest:      5 s from home -> nothing should move.
2. Push:      ramp a horizontal force on the left block (outward, -x) at three heights;
              report whether it slides or tips first, and at what force.
3. Insertion: hand moves straight down to the goal at moderate speed -> should succeed.
4. Side nudge: held block half inserted, then pushed 5 mm sideways -> the block should slide,
              not tip (this is the corrective behaviour residual RL has to learn).
5. Top landing: held block comes down 1.2 cm off-centre, onto the right block's top face ->
              should fail (block knocked over or insertion blocked): shoving from above does not work.
"""
import mujoco
import numpy as np

from rrl import config, scene
from rrl.scene_builder import chamfer_wd
from scripts.render_snapshot import render_views

DT = 0.002


def standing_state(model, data):
    out = {}
    for b in ("block_left", "block_right"):
        q = lambda j: float(data.qpos[model.jnt_qposadr[model.joint(f"{b}_{j}").id]])
        out[b] = dict(dx=q("x"), dy=q("y"), dz=q("z"), tilt=q("tilt"))
    return out


def fmt_state(st):
    return "  ".join(f"{b[6:]}: dx={s['dx']*1e3:+.1f}mm dy={s['dy']*1e3:+.1f}mm "
                     f"tilt={np.degrees(s['tilt']):+.1f}deg" for b, s in st.items())


def move_hand(model, data, target, speed):
    """Move the mocap in a straight line to target at the given speed (m/s), then settle 0.5 s."""
    start = data.mocap_pos[0].copy()
    n = max(1, int(np.linalg.norm(target - start) / speed / DT))
    for i in range(1, n + 1):
        data.mocap_pos[0] = start + (target - start) * i / n
        mujoco.mj_step(model, data)
    for _ in range(250):
        mujoco.mj_step(model, data)


def test_rest(model, data):
    scene.reset_home(model, data)
    hand0 = data.body("held_block").xpos.copy()
    for _ in range(int(5 / DT)):
        mujoco.mj_step(model, data)
    drift = np.linalg.norm(data.body("held_block").xpos - hand0)
    st = standing_state(model, data)
    print(f"[1] rest 5 s: held block drift {drift*1e3:.2f} mm | {fmt_state(st)}")
    ok = drift < 2e-3 and all(abs(s["dx"]) < 1e-3 and abs(s["tilt"]) < 0.01 for s in st.values())
    return ok


def test_push(model, data):
    results = []
    hz = config.load()["scene"]["standing_block"]["size"][2] / 2
    for label, h in (("low (1 cm above base)", -hz + 0.01), ("mid (centre)", 0.0), ("top (1 cm below top)", hz - 0.01)):
        scene.reset_home(model, data)
        data.mocap_pos[0][2] += 0.1  # keep the arm out of the way
        for _ in range(250):
            mujoco.mj_step(model, data)
        bid = model.body("block_left").id
        x0 = data.qpos[model.jnt_qposadr[model.joint("block_left_x").id]]
        event, f_at = "nothing (up to 1 N)", None
        for i in range(int(3.0 / DT)):
            f = min(1.0, 1.0 * i / int(2.0 / DT))
            F = np.array([-f, 0, 0])
            r = np.array([0, 0, h])  # application point relative to the block centre
            data.xfrc_applied[bid, :3] = F
            data.xfrc_applied[bid, 3:] = np.cross(r, F)
            mujoco.mj_step(model, data)
            st = standing_state(model, data)["block_left"]
            if abs(st["tilt"]) > np.radians(30):
                event, f_at = "TIPS", f
                break
            if abs(st["dx"] - x0) > 0.01 and abs(st["tilt"]) < np.radians(3):  # a tall block tipping also moves its centre
                event, f_at = "slides", f
                break
        data.xfrc_applied[:] = 0
        results.append((label, event, f_at))
        print(f"[2] push at {label:22s}: {event}" + (f" at {f_at:.2f} N" if f_at else ""))
    return results


def test_insertion(model, data, speed=0.05):
    scene.reset_home(model, data)
    goal = data.site("goal").xpos.copy()
    target = data.mocap_pos[0].copy()
    target[2] -= data.body("held_block").xpos[2] - goal[2]
    move_hand(model, data, target, speed)
    err = np.linalg.norm(data.body("held_block").xpos - goal)
    st = standing_state(model, data)
    print(f"[3] straight insertion at {speed*100:.0f} cm/s: goal error {err*1e3:.1f} mm | {fmt_state(st)}")
    return err < 0.02 and all(abs(s["tilt"]) < np.radians(10) for s in st.values())


def test_side_nudge(model, data, push=0.005, speed=0.01):
    """Held block half inserted (centred), then pushed sideways into the right block, low down."""
    scene.reset_home(model, data)
    target = data.mocap_pos[0].copy()
    target[2] -= data.body("held_block").xpos[2] - (data.site("goal").xpos[2] + 0.02)
    move_hand(model, data, target, 0.05)
    target[0] += push
    move_hand(model, data, target, speed)
    st = standing_state(model, data)
    r = st["block_right"]
    ok = r["dx"] > 0.5 * push and abs(r["tilt"]) < np.radians(10)
    print(f"[4] side nudge {push*1e3:.0f} mm at {speed*100:.0f} cm/s (block half inserted): right block "
          f"{'slides' if ok else 'does NOT slide cleanly'} | {fmt_state(st)}")
    render_views(model, data, "results/snapshots", prefix="g1_nudge_")
    return ok


def test_chamfer_guide(model, data, speed=0.02, offset=0.006):
    """Held block comes down 6 mm off-centre (onto the chamfer): it should be guided in."""
    scene.reset_home(model, data)
    data.mocap_pos[0][0] += offset
    for _ in range(250):
        mujoco.mj_step(model, data)
    target = data.mocap_pos[0].copy()
    target[2] -= data.body("held_block").xpos[2] - data.site("goal").xpos[2]
    move_hand(model, data, target, speed)
    st = standing_state(model, data)
    held = data.body("held_block").xpos
    depth = data.site("goal").xpos[2] - held[2]
    ok = depth > -0.01 and all(abs(s["tilt"]) < np.radians(10) for s in st.values())
    print(f"[6] landing {offset*1e3:.0f} mm off-centre (on the chamfer) at {speed*100:.0f} cm/s: "
          f"{'guided in' if ok else 'NOT guided in'} (held block {-depth*1e3:+.1f} mm vs goal height) | {fmt_state(st)}")
    return ok


def test_top_landing(model, data, speed=0.02, offset=None):
    """Held block comes down far enough off-centre to land on the flat top of the right block."""
    sc = config.load()["scene"]
    if offset is None:  # held block's centre over the inner end of the flat top (past the chamfer)
        offset = sc["gap"] / 2 + chamfer_wd(sc["standing_block"]["chamfer"], sc["standing_block"]["size"][0])[0]
    scene.reset_home(model, data)
    data.mocap_pos[0][0] += offset
    for _ in range(250):
        mujoco.mj_step(model, data)
    target = data.mocap_pos[0].copy()
    target[2] -= data.body("held_block").xpos[2] - data.site("goal").xpos[2]
    move_hand(model, data, target, speed)
    st = standing_state(model, data)
    goal_err = np.linalg.norm(data.body("held_block").xpos - data.site("goal").xpos)
    tipped = abs(st["block_right"]["tilt"]) > np.radians(10)
    failed = tipped or goal_err > 0.02
    print(f"[5] landing {offset*1e3:.0f} mm off-centre (on the right block's top) at {speed*100:.0f} cm/s: "
          f"{'right block KNOCKED OVER' if tipped else ('insertion blocked' if goal_err > 0.02 else 'inserted anyway')}"
          f" | {fmt_state(st)}")
    render_views(model, data, "results/snapshots", prefix="g1_toplanding_")
    return failed


def main():
    model, data = scene.load()
    ok_rest = test_rest(model, data)
    test_push(model, data)
    ok_ins = test_insertion(model, data)
    ok_nudge = test_side_nudge(model, data)
    ok_top = test_top_landing(model, data)
    ok_chamfer = test_chamfer_guide(model, data)
    print()
    print("G1 summary")
    print("  rest stable           :", "PASS" if ok_rest else "FAIL")
    print("  straight insertion    :", "PASS" if ok_ins else "FAIL")
    print("  side nudge slides     :", "PASS" if ok_nudge else "FAIL")
    print("  top landing fails     :", "PASS" if ok_top else "FAIL")
    print("  chamfer guides in     :", "PASS" if ok_chamfer else "FAIL")


if __name__ == "__main__":
    main()
