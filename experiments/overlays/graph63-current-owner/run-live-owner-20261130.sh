#!/usr/bin/env bash
set -euo pipefail

repo=/home/kanascale/Ember
root="$repo/experiments/results/h20-2026-11-30-graph63-current-owner"
test "$#" -eq 2
claim="$1"
output="$root/$2"
python=/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe/bin/python

test ! -e "$output"
mkdir -p "$root"
cd "$repo/experiments"
"$python" run_graph63_live_owner_probe.py \
  --claim-id "$claim" \
  --gpus 0 1 2 3 \
  --worktree "$repo/experiments/runs/sglang-graph63-current-20261130" \
  --foundry /home/kanascale/ember-baselines/overlays/sglang-direct-template \
  --model /home/kanascale/models/Qwen3-32B \
  --layout "$repo/experiments/overlays/graph63-current-owner/shared-region-layout.json" \
  --offsets "$repo/experiments/overlays/graph63-current-owner/activation-views.json" \
  --library /tmp/ember-graph63-flashinfer-packet-20261130.so \
  --output "$output" \
  --port 31884 --startup-timeout 480
