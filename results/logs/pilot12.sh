#!/bin/bash
# pilot 11: 2 mm clearance; each line of pilot12_cmds.txt is one run
cd /ws
parallel -j 12 --line-buffer < results/logs/pilot12_cmds.txt
echo PILOT12_DONE
