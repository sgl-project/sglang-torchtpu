#!/usr/bin/env bash
# Whole A/B on one Falcon session: setup, then SPLIT=1 and SPLIT=0 at
# mem_fraction_static 0.83, each with smoke, fixed-token greedy outputs, the c256
# bench and one decode xprof capture. Status in /tmp/tpu_logs/engram_split/drive.status.
# Copy this directory to the pod, then:
#   setsid nohup bash <dir>/drive.sh > /tmp/drive.out 2>&1 < /dev/null &
# Env: BRANCH / BUNDLE / HEAD as in setup.sh.
HERE=$(cd "$(dirname "$0")" && pwd)
L=/tmp/tpu_logs/engram_split; mkdir -p $L
echo SETUP > $L/drive.status
bash $HERE/setup.sh > $L/setup.nohup 2>&1 || { echo SETUP_FAIL > $L/drive.status; exit 1; }
run() {  # $1 label, $2 recipe
  for i in $(seq 1 90); do fuser /dev/vfio/* >/dev/null 2>&1 || break; sleep 2; done
  echo "$1 RUNNING" > $L/drive.status
  ( RECIPE=$2 bash $HERE/run_recipe.sh $1 both > $L/$1.nohup 2>&1; echo "$1 DONE rc=$?" > $L/drive.status ) &
  local p=$!
  for i in $(seq 1 1800); do [ -f $L/run_$1_prof/server.log ] && break; sleep 2; done
  bash $HERE/capture_decode.sh $L/run_$1_prof $1 reuse
  wait $p
}
run split deepseek_v41_flash_dspark_fp8_engram_split_c256
run base deepseek_v41_flash_dspark_fp8_engram_mixed_083_c256
echo ALL_DONE >> $L/drive.status
