#!/bin/bash
# Official Fig. 2, Residual RL: D1 (e = 9 mm, b = 0.2, combo, lr 1e-4), walls, slope8 same 2 mm, r = 0; 10 seeds x 500K
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 10 --line-buffer < results/logs/fig2full_res_cmds.txt
echo FIG2FULL_RES_DONE
