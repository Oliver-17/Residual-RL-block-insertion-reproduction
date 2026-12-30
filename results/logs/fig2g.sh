#!/bin/bash
# Fig. 2 round g pilot D1: A3 (e = 9 mm, b = 0.2, combo) with lr 1e-4; x3 seeds, 200K steps
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 3 --line-buffer < results/logs/fig2g_cmds.txt
echo FIG2G_DONE
