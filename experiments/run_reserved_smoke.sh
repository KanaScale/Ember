#!/usr/bin/env bash
# Run only inside the matching GPU scheduler reservation. Cancel it on exit.
set -euo pipefail

: "${EMBER_RESERVATION_ID:?missing reservation ID}"
: "${EMBER_GPU_ID:?missing physical GPU ID}"
: "${EMBER_RESERVATION_START:?missing UTC start}"
: "${EMBER_RESERVATION_END:?missing UTC end}"
: "${EMBER_MODEL_DIR:?missing model path}"
: "${EMBER_OUTPUT_DIR:?missing output path}"
: "${EMBER_PYTHON:?missing Python path}"

umask 077
cd "$(dirname "$0")/.."
cancel_reservation=0
cleanup() {
  if (( cancel_reservation )); then
    /usr/local/bin/scheduler reserve cancel "$EMBER_RESERVATION_ID" || true
  fi
  if [[ "${EMBER_RESTORE_LINGER:-0}" == "1" ]]; then
    loginctl disable-linger "$(id -un)" || true
  fi
}
trap cleanup EXIT

now=$(date -u +%s)
start=$(date -u -d "$EMBER_RESERVATION_START" +%s)
end=$(date -u -d "$EMBER_RESERVATION_END" +%s)
if (( now < start || now >= end )); then
  echo "Outside the GPU reservation window; no GPU work started" >&2
  exit 1
fi
cancel_reservation=1

status=$(/usr/local/bin/scheduler status --gpus "$EMBER_GPU_ID")
if ! printf '%s' "$status" | python3 -c '
import json, sys
reservation_id, gpu_id = sys.argv[1:]
status = json.load(sys.stdin)
ok = any(item.get("id") == reservation_id and gpu_id in item.get("active_gpu_ids", [])
         for item in status.get("my_allocations", []))
raise SystemExit(0 if ok else 1)
' "$EMBER_RESERVATION_ID" "$EMBER_GPU_ID"; then
  echo "Reservation not active for this account and GPU; no GPU work started" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$EMBER_GPU_ID"
export LD_LIBRARY_PATH="$HOME/envs/foundry-native-deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
echo "Starting Ember smoke test on physical GPU $EMBER_GPU_ID at $(date -u +%FT%TZ)"

set +e
timeout 6500 "$EMBER_PYTHON" -m experiments.gpu_smoke \
  --model "$EMBER_MODEL_DIR" --output "$EMBER_OUTPUT_DIR" --timeout 900
result=$?
set -e
echo "Ember smoke exit code: $result at $(date -u +%FT%TZ)"
exit "$result"
