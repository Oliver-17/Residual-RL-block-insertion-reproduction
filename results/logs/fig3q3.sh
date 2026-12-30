#!/bin/bash
# Fig. 3 sim stand-in (b) with the Q3 config (one-time success bonus 0.5, q_clip [-50, 0.5]):
# each standing block independently 0 / +20 / -20 deg at every reset, 10 seeds x 300K steps.
cd /ws
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in $(seq 0 9); do
  echo "python scripts/train.py --algo residual --steps 300000 --set hand_controller.goal_error=0.009 --lr 1e-4 --expl-noise 0.03 --target-noise 0.05 --actor-reg 0.1 --bonus 0.5 --set env.terminate_on_success=true --set 'td3.q_clip=[-50, 0.5]' --set 'env.rot_choices=[0.0, 0.3490659, -0.3490659]' --tag _fig3q3 --seed $s 2>&1 | grep --line-buffered -v -i warn"
done | parallel -j 10 --line-buffer
echo FIG3Q3_DONE
