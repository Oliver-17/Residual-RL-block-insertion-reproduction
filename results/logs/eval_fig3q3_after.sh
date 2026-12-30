#!/bin/bash
cd ~/residualrl_ws
until grep -q FIG3Q3_DONE results/logs/fig3q3.log; do sleep 30; done
./docker/run.sh python scripts/eval_fig3.py --n 50 --tag _fig3q3 2>&1 | grep -v -i warn > results/logs/eval_fig3q3.log
echo EVAL3Q3_DONE >> results/logs/eval_fig3q3.log
