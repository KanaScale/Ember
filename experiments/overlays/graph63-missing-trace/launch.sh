#!/usr/bin/env bash
set -Eeuo pipefail

lease_id=r_051fae6a761a48bfbd88ba8e79b0ec91
repo=/home/kanascale/Ember
root=$repo/experiments/runs/graph63-missing-trace-2026-11-30-15utc
python=/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe/bin/python

cleanup() {
  scheduler reserve cancel "$lease_id" > "$repo/experiments/runs/graph63-missing-trace-2026-11-30-15utc-release.json" 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# The reservation begins at 2026-11-30 15:00:00 UTC. No CUDA process starts
# before this boundary; the runner independently verifies the active lease.
while (( $(date -u +%s) < 1796050800 )); do
  sleep 15
done

cd "$repo"
"$python" experiments/run_graph63_missing_trace.py "$root" \
  --reservation-id "$lease_id" --gpus 4 5 6 7 --budget 480
