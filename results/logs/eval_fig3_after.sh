#!/bin/bash
cd ~/residualrl_ws
until grep -q FIG3_DONE results/logs/fig3.log; do sleep 30; done
./docker/run.sh python scripts/eval_fig3.py --n 50 2>&1 | grep -v -i warn > results/logs/eval_fig3.log
echo EVAL3_DONE >> results/logs/eval_fig3.log
