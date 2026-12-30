#!/bin/bash
# re-evaluate every Fig. 2 checkpoint with 100 episodes (single-threaded workers: torch threads oversubscribed the CPU)
cd ~/residualrl_ws
./docker/run.sh bash -c "cd /ws && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/ws python scripts/reeval_fig2.py --n 100 --workers 30" 2>&1 | grep -v -i warn
echo REEVAL_DONE
