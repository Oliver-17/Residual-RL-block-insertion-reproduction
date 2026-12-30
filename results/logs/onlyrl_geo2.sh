#!/bin/bash
# Only RL geometry pilots 2: steeper same-direction slopes (17 mm / 30 deg, 25 mm / 40 deg), 2 mm clearance, walls, b=0.5, 150K
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c "
from rrl import config, scene
for d in (0.017, 0.025):
    c = config.load(); c['scene']['standing_block']['chamfer'] = [0.03, d]; print(scene.scene_path(c))"
parallel -j 6 --line-buffer < results/logs/onlyrl_geo2_cmds.txt
echo GEO2_DONE
