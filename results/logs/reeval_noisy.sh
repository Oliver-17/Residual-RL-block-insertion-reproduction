#!/bin/bash
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/reeval_noisy.py 2>&1 | grep -v -i warn
echo NOISY_DONE
