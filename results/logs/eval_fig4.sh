#!/bin/bash
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while ! grep -q FIG4_DONE results/logs/fig4.log; do sleep 30; done
python scripts/eval_fig4.py --n 100 --workers 28 2>&1 | grep -v -i warn
echo EVAL4_DONE
