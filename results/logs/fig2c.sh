#!/bin/bash
# Fig. 2 round c: success bonus b=0.5; residual combo x5 seeds + Only RL x5 seeds; 2 mm, 15 mm, r=0, 500K steps
cd /ws
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
parallel -j 10 --line-buffer < results/logs/fig2c_cmds.txt
echo FIG2C_DONE
