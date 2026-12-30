#!/bin/bash
# Fig. 4 (a)(b)(c) with the Q3 config (Q2 + one-time success bonus 0.5, q_clip [-50, 0.5]), 10 seeds x 300K per point.
# r = 0 reuses the Fig. 2 Q3 runs (checkpoints at 200/250/300K).
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 12 --line-buffer < results/logs/fig4q3_cmds.txt
echo FIG4Q3_DONE
