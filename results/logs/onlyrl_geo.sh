#!/bin/bash
# Only RL geometry pilots (keep-out walls, b=0.5, r=0, 150K): which geometry lets Only RL find its first successes?
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c "
import copy, yaml
from rrl import config, scene
c = config.load(); c['scene']['gap'] = 0.036; print(scene.scene_path(c))"
parallel -j 12 --line-buffer < results/logs/onlyrl_geo_cmds.txt
echo GEO_DONE
