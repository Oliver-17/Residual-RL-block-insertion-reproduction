#!/bin/bash
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reeval_fig2.py --tag _fig2r --n 100 --workers 28 2>&1 | grep -v -i warn
cp results/fig2/reeval_summary.csv results/fig2/reeval_summary_r.csv
cp results/fig2/reeval_episodes.csv results/fig2/reeval_episodes_r.csv
echo REEVAL_R_DONE
while ! grep -q FIG2RL_DONE results/logs/fig2rl.log; do sleep 30; done
python scripts/reeval_fig2.py --tag _fig2q --n 100 --workers 28 2>&1 | grep -v -i warn
cp results/fig2/reeval_summary.csv results/fig2/reeval_summary_q10.csv
cp results/fig2/reeval_episodes.csv results/fig2/reeval_episodes_q10.csv
echo REEVAL_Q10_DONE
