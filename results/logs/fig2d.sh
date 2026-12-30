#!/bin/bash
# Fig. 2 round d: keep-out walls (x +-5.2, y +-2 cm); success bonus b in {0.2, 0.5};
# residual combo x5 + Only RL x5 per b; 2 mm clearance, success_disp 15 mm, r=0, 500K steps
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 20 --line-buffer < results/logs/fig2d_cmds.txt
echo FIG2D_DONE
