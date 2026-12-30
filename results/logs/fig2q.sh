#!/bin/bash
# Critic-stabilisation pilots on D1 (e 9 mm, combo, lr 1e-4), 3 seeds x 500K each:
# Q1 D1 + target clip [-50, 20]; Q2 T1 (terminate, b 0) + clip [-50, 0]; Q3 T2 (terminate, b 0.5 once) + clip [-50, 0.5];
# Q4 D1 + Huber critic loss
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 12 --line-buffer < results/logs/fig2q_cmds.txt
echo FIG2Q_DONE
