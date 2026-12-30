#!/bin/bash
# Fig. 2 run b: as fig2 but 2 mm clearance and success_disp 15 mm (r=0, 500K steps)
cd /ws
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
parallel -j 9 --line-buffer < results/logs/fig2b_cmds.txt
echo FIG2B_DONE
