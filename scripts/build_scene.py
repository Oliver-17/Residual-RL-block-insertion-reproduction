"""Generate assets/scene.xml from assets/scene_template.xml and configs/base.yaml.

    python scripts/build_scene.py && python scripts/make_home.py
"""
from rrl import config
from rrl.scene_builder import ASSETS, render_xml, v


def main():
    cfg = config.load()
    s, g = cfg["scene"], config.scene_geometry(cfg)
    hb = s["held_block"]
    (ASSETS / "scene.xml").write_text(render_xml(cfg))
    print("wrote", ASSETS / "scene.xml")
    print("  standing blocks at", v(g["block_left"]), "/", v(g["block_right"]),
          f"| gap {s['gap']*100:.1f} cm, held block {hb['size'][0]*100:.1f} cm wide")
    print("  goal", v(g["goal"]), "| hand home", v(g["hand_home"]))


if __name__ == "__main__":
    main()
