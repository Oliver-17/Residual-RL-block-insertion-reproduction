#!/bin/bash
cd ~/residualrl_ws
until grep -q FIG4Q3_DONE results/logs/fig4q3.log; do sleep 60; done
./docker/run.sh env OMP_NUM_THREADS=1 python scripts/eval_fig4.py --n 100 --tag _fig4q3 2>&1 | grep -v -i warn > results/logs/eval_fig4q3.log
echo EVAL4Q3_DONE >> results/logs/eval_fig4q3.log
