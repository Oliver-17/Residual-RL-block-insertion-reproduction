#!/bin/bash
# Fig. 4 (a)(b)(c) with the Q2 config (reproduction), 10 seeds x 300K per point:
# (a) r in {0.05..0.3} (r = 0 reuses Fig. 2 Q2); (b) sigma in {0.01, 0.025, 0.05, 0.075, 0.1}, mu = 0;
# (c) mu in {0.05, 0.1, 0.15, 0.2}, sigma = 0.05 (mu = 0 is (b) sigma = 0.05)
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 12 --line-buffer < results/logs/fig4_cmds.txt
echo FIG4_DONE
