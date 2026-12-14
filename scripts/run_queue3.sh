#!/usr/bin/env bash
# ETTm1 orchestration (CPU) and Weather training (GPU) run in parallel; Weather orchestration follows.
cd "$(dirname "$0")/../src"
PY=../.venv/Scripts/python
LOG=../logs
( DATASET=ETTm1 $PY run_orchestration.py --horizons 192 336 720 > $LOG/orch_ETTm1_rest.log 2>&1;
  echo "$(date +%H:%M) ETTm1 orchestration done" >> $LOG/queue.log ) &
echo "$(date +%H:%M) Weather start" >> $LOG/queue.log
DATASET=Weather RUN_TAG=_light $PY -u train.py --stage pool --models Linear NLinear DLinear RLinear RMLP iTransformer > $LOG/Weather_light.log 2>&1 &
DATASET=Weather RUN_TAG=_patchtst AMP=1 $PY -u train.py --stage pool --models PatchTST > $LOG/Weather_patchtst.log 2>&1
wait
echo "$(date +%H:%M) Weather training done" >> $LOG/queue.log
DATASET=Weather $PY run_orchestration.py > $LOG/orch_Weather.log 2>&1
echo "$(date +%H:%M) Weather orchestration done" >> $LOG/queue.log
echo "$(date +%H:%M) ALL DONE" >> $LOG/queue.log
