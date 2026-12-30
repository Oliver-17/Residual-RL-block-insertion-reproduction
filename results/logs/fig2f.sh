#!/bin/bash
# Fig. 2 round f pilot, all e = 9 mm: B1 b=0.1, B2 b=0, C1 b=0.2 with exploration noise 0.1;
# residual combo otherwise, x3 seeds, 200K steps, walls on, slope8 same 2 mm, success_disp 15 mm, r=0
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 9 --line-buffer < results/logs/fig2f_cmds.txt
echo FIG2F_DONE
