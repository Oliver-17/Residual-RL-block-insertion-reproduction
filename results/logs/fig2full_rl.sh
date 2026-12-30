#!/bin/bash
# Official Fig. 2, Only RL: D1 hyperparameters but actor_reg = 0 (b = 0.2, lr 1e-4, expl 0.03, target noise 0.05), walls, r = 0; 10 seeds x 500K
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 10 --line-buffer < results/logs/fig2full_rl_cmds.txt
echo FIG2FULL_RL_DONE
