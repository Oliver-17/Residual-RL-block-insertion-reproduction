#!/bin/bash
# Only RL for the Q2 env (terminate, b 0, clip [-50,0]) and Q3 env (terminate, b 0.5 once, clip [-50,0.5]);
# TD3 as Q2/Q3 but actor_reg 0; 10 seeds x 500K each
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 10 --line-buffer < results/logs/fig2rl_cmds.txt
echo FIG2RL_DONE
