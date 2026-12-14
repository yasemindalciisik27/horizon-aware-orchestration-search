#!/usr/bin/env bash
# Sequential training queue for the additional datasets; started after the ETTh1 runs finish.
# Each dataset runs two processes in parallel: the light pool and PatchTST.
cd "$(dirname "$0")/../src"
PY=../.venv/Scripts/python
LOG=../logs

# wait for the ETTh1 PatchTST pool + baseline (32 runs) and the light pool (288 runs)
while true; do
  n_pt=$(ls ../results/preds/H*/PatchTST_*_test.npy 2>/dev/null | wc -l)
  n_all=$(ls ../results/preds/H*/*_s?_test.npy 2>/dev/null | wc -l)
  [ "$n_pt" -ge 32 ] && [ "$n_all" -ge 320 ] && break
  sleep 60
done
echo "$(date +%H:%M) ETTh1 done" >> $LOG/queue.log
DATASET=ETTh1 $PY run_orchestration.py > $LOG/orch_ETTh1.log 2>&1
echo "$(date +%H:%M) ETTh1 orchestration done" >> $LOG/queue.log

for DS in ETTh2 ETTm1 Weather; do
  AMPFLAG=0; [ "$DS" != "ETTh2" ] && AMPFLAG=1
  echo "$(date +%H:%M) $DS start" >> $LOG/queue.log
  DATASET=$DS RUN_TAG=_light $PY -u train.py --stage pool --models Linear NLinear DLinear RLinear RMLP iTransformer \
    > $LOG/${DS}_light.log 2>&1 &
  DATASET=$DS RUN_TAG=_patchtst AMP=$AMPFLAG $PY -u train.py --stage pool --models PatchTST \
    > $LOG/${DS}_patchtst.log 2>&1
  wait
  echo "$(date +%H:%M) $DS training done" >> $LOG/queue.log
  DATASET=$DS $PY run_orchestration.py > $LOG/orch_$DS.log 2>&1
  echo "$(date +%H:%M) $DS orchestration done" >> $LOG/queue.log
done
echo "$(date +%H:%M) ALL DONE" >> $LOG/queue.log
