#!/usr/bin/env bash
# Weather training starts while the ETTm1 orchestration is still running on the CPU.
cd "$(dirname "$0")/../src"
PY=../.venv/Scripts/python
LOG=../logs
DS=Weather
echo "$(date +%H:%M) $DS start" >> $LOG/queue.log
DATASET=$DS RUN_TAG=_light $PY -u train.py --stage pool --models Linear NLinear DLinear RLinear RMLP iTransformer > $LOG/${DS}_light.log 2>&1 &
DATASET=$DS RUN_TAG=_patchtst AMP=1 $PY -u train.py --stage pool --models PatchTST > $LOG/${DS}_patchtst.log 2>&1
wait
echo "$(date +%H:%M) $DS training done" >> $LOG/queue.log
# wait for the ETTm1 orchestration so that the two do not compete for memory
until grep -q "ETTm1 orchestration done\|ETTm1 orch exited" $LOG/queue.log; do sleep 60; done
DATASET=$DS $PY run_orchestration.py > $LOG/orch_$DS.log 2>&1
echo "$(date +%H:%M) $DS orchestration done" >> $LOG/queue.log
echo "$(date +%H:%M) ALL DONE" >> $LOG/queue.log
