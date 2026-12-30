#!/bin/bash
# N0 / N1: like Q2 but WITHOUT terminate_on_success (fixed 50-step episodes), bonus 0; N1 adds clip [-50, 0].
# Separates "tight return range + clip" from "episode ends at success". 3 seeds x 500K each.
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 6 --line-buffer < results/logs/fig2n_cmds.txt
echo FIG2N_DONE
