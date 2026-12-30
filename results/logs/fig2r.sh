#!/bin/bash
# R2: Q2 with rlkit TD3 defaults (expl 0.1, target noise 0.2, actor_reg 0; lr 1e-4), 3 seeds x 500K;
# plus Q2 and Q3 seeds 3-9 (seeds 0-2 already run, same code) -> 10 seeds each
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 17 --line-buffer < results/logs/fig2r_cmds.txt
echo FIG2R_DONE
