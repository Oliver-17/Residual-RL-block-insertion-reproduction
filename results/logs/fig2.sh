#!/bin/bash
# Fig. 2 reproduction: 8 mm same-direction sloped blocks, 1 mm clearance, start +-4 cm, P controller, r=0, 500K steps
cd /ws
parallel -j 9 --line-buffer < results/logs/fig2_cmds.txt
echo FIG2_DONE
