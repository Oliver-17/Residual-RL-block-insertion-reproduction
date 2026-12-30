#!/bin/bash
# pilot 11: 2 mm clearance; each line of pilot11_cmds.txt is one run
cd /ws
parallel -j 12 --line-buffer < results/logs/pilot11_cmds.txt
echo PILOT11_DONE
