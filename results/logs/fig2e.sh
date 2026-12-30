#!/bin/bash
# Fig. 2 round e pilot: pi_H goal-estimate error e (A1 e=9mm b=0.5, A2 e=6mm b=0.5, A3 e=9mm b=0.2);
# residual combo x3 seeds, 200K steps, walls on, slope8 same 2 mm, success_disp 15 mm, r=0
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 9 --line-buffer < results/logs/fig2e_cmds.txt
echo FIG2E_DONE
