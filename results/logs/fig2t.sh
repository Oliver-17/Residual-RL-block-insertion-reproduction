#!/bin/bash
# Fig. 2 pilot T: D1 + terminate_on_success (episode ends at success); T1 bonus 0, T2 one-time bonus 0.5; x3 seeds, 500K
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
parallel -j 6 --line-buffer < results/logs/fig2t_cmds.txt
echo FIG2T_DONE
