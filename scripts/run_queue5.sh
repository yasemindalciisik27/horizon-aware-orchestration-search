#!/usr/bin/env bash
# Resume after the 14 Dec 03:18 reboot: finished PatchTST configs are skipped by train.py, then the Weather orchestration.
cd "$(dirname "$0")/../src"
PY=../.venv/Scripts/python
LOG=../logs
echo "$(date +%H:%M) Weather PatchTST resume (after reboot)" >> $LOG/queue.log
DATASET=Weather RUN_TAG=_patchtst AMP=1 $PY -u train.py --stage pool --models PatchTST >> $LOG/Weather_patchtst.log 2>&1
echo "$(date +%H:%M) Weather training done" >> $LOG/queue.log
DATASET=Weather $PY run_orchestration.py > $LOG/orch_Weather.log 2>&1
echo "$(date +%H:%M) Weather orchestration done" >> $LOG/queue.log
echo "$(date +%H:%M) ALL DONE" >> $LOG/queue.log
