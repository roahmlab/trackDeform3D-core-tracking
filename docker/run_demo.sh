#!/usr/bin/env bash
# The four commands of run_all.sh, then docker/evaluate.py.
# CLIP_SECONDS=10 is the setting of run_all.sh, 5 that of the shipped dataset.
# SKIP_TRACKING=1 repeats only the evaluation.
set -uo pipefail
cd "$(dirname "$0")/.."
sec="${CLIP_SECONDS:-10}"
status=0
run() {
  local t0=$SECONDS name="$1"
  timeout "${TRACK_TIMEOUT:-3000}" python "$@" > "output/${name%.py}.log" 2>&1
  local rc=$?
  echo "[demo] $name exit $rc, $((SECONDS - t0)) s"
  if [ "$rc" -ne 0 ]; then tail -n 15 "output/${name%.py}.log"; status=1; fi
}
if [ -z "${SKIP_TRACKING:-}" ]; then
  run dlo_tracking.py --chunk 1 --clip_seconds "$sec" --n_keypoints 15
  run bdlo_tracking.py --chunk 7 --clip_seconds "$sec" --n_keypoints 25 --keypoints_per_segment 4 4 3 3 5
  run fabric_tracking.py --chunk 14 --clip_seconds "$sec"
  run cloth_tracking.py --chunk 0 --clip_seconds "$sec" --segment_interior_nodes "1,1,5,3,5,1,1,7"
fi
sections=(runs)
if [ -d datasets/rope ]; then
  if [ "$sec" = 5 ]; then sections+=(shipped); fi
  sections+=(dataset)
fi
python docker/evaluate.py --sections "${sections[@]}" || status=1
exit "$status"
