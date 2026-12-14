#!/usr/bin/env bash
# Weather on the GPU, one process at a time (the large PatchTST does not fit next to a second process);
# the ETTm1 orchestration keeps running on the CPU in parallel.
cd "$(dirname "$0")/../src"
PY=../.venv/Scripts/python
LOG=../logs
echo "$(date +%H:%M) Weather restart (sequential)" >> $LOG/queue.log
DATASET=Weather RUN_TAG=_light $PY -u train.py --stage pool --models Linear NLinear DLinear RLinear RMLP iTransformer > $LOG/Weather_light.log 2>&1
echo "$(date +%H:%M) Weather light done" >> $LOG/queue.log
DATASET=Weather RUN_TAG=_patchtst AMP=1 $PY -u train.py --stage pool --models PatchTST > $LOG/Weather_patchtst.log 2>&1
echo "$(date +%H:%M) Weather training done" >> $LOG/queue.log
# the Weather orchestration starts once the ETTm1 orchestration has written its last summary
until [ -f ../results/ETTm1/summary_H720.json ]; do sleep 60; done
grep -q "ETTm1 orchestration done" $LOG/queue.log || echo "$(date +%H:%M) ETTm1 orchestration done" >> $LOG/queue.log
DATASET=Weather $PY run_orchestration.py > $LOG/orch_Weather.log 2>&1
echo "$(date +%H:%M) Weather orchestration done" >> $LOG/queue.log
echo "$(date +%H:%M) ALL DONE" >> $LOG/queue.log
