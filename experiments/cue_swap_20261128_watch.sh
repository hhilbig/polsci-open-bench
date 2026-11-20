#!/bin/bash
# Watch the three cue-swap jobs on Hive from the primary Mac, report progress with
# jobstatus, and rsync the outputs when no job is pending or running.
# Usage (from the repository root): caffeinate -i bash experiments/cue_swap_20261128_watch.sh
JOBS=26116273,26116275,26116276
REMOTE=/nfs/hive/scratch/hhilbig/polsci-cueswap-20261128/output/sidecar/cue_swap_20261128/
LOCAL=output/sidecar/cue_swap_20261128/
LOG=${LOCAL}watch.log
ID=cue-swap-20261128
mkdir -p "$LOCAL"
finish() { jobstatus set $ID --host hive --state "$1" --note "$2"; echo "$(date -Is) $1: $2" >> "$LOG"; }
trap 'finish failed "watcher stopped before the jobs ended"' TERM INT
jobstatus set $ID --host hive --project "LLM differential error" \
  --task "Code UK manifesto sentences under their own and the other party's title" \
  --total 3 --unit models --log "$PWD/$LOG" --note "three Hive jobs queued" --done 0
for i in $(seq 150); do
  out=$(hssh hive "sacct -j $JOBS -n -X -P -o JobID,State" 2>&1); rc=$?
  if [[ $rc -ne 0 ]]; then echo "$(date -Is) ssh rc=$rc ${out:0:120}" >> "$LOG"; sleep 240; continue; fi
  done_n=$(grep -c "COMPLETED" <<<"$out" || true)
  active=$(grep -c "PENDING\|RUNNING\|REQUEUED\|COMPLETING\|PREEMPTED" <<<"$out" || true)
  echo "$(date -Is) $(tr '\n' ' ' <<<"$out")" >> "$LOG"
  jobstatus set $ID --host hive --done "$done_n" --note "$done_n of 3 models finished, $active queued or running"
  if [[ $active -eq 0 ]]; then
    for k in $(seq 10); do
      rsync -a --partial -e hssh hive:$REMOTE $LOCAL >> "$LOG" 2>&1 && break
      sleep 60
    done
    if [[ $done_n -eq 3 ]]; then finish finished "3 of 3 models finished; outputs copied"
    else finish failed "$done_n of 3 models completed: $(tr '\n' ' ' <<<"$out")"; fi
    trap - TERM INT
    exit 0
  fi
  sleep 240
done
finish failed "watcher timed out after 10 hours with jobs still active"
