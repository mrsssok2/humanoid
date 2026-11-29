#!/usr/bin/env bash
# RL phase 2 stage 1 on RunPod (or any CUDA box). Resumable: run it again (or let the loop restart it) and training
# continues from the newest checkpoint on the network volume. NOT run yet.
#   bash scripts/runpod_train.sh [--smoke]          env: CKPT (default /workspace/rl_runs/stage1), REPO_URL, BRANCH
# Put CKPT on the pod's NETWORK VOLUME (/workspace) so it survives pod restarts / spot preemption.
set -uo pipefail
REPO_URL=${REPO_URL:-https://github.com/mrsssok2/humanoid.git}
BRANCH=${BRANCH:-master}
CKPT=${CKPT:-/workspace/rl_runs/stage1$([ "${1:-}" = --smoke ] && echo _smoke)}
WORK=/workspace/humanoid
MAX_RESTARTS=${MAX_RESTARTS:-5}
mkdir -p "$CKPT"
# budget guard (~$10 total): no full run before the smoke run's MEASURED estimate exists (scripts/rl_estimate.py)
if [ "${1:-}" != --smoke ] && [ ! -s "${CKPT}_smoke/estimate.json" ] && [ "${ALLOW_FULL:-0}" != 1 ]; then
  echo "refusing the full run: run '$0 --smoke' first, then: python scripts/rl_estimate.py ${CKPT}_smoke --usd-per-h PRICE > ${CKPT}_smoke/estimate.json"
  exit 2
fi
[ -d "$WORK/.git" ] || git clone --depth 1 -b "$BRANCH" "$REPO_URL" "$WORK"
git -C "$WORK" pull --ff-only || true
git -C "$WORK" rev-parse HEAD > "$CKPT/repo_commit.txt"
[ -d /workspace/venv ] || python3 -m venv /workspace/venv
/workspace/venv/bin/pip install -q -r "$WORK/requirements-train.txt"
/workspace/venv/bin/pip freeze > "$CKPT/pip_freeze.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$CKPT/gpu.txt"
for i in $(seq 1 "$MAX_RESTARTS"); do
  [ -f "$CKPT/DONE" ] && { echo "done: $CKPT/DONE"; [ "${1:-}" = --smoke ] && /workspace/venv/bin/python "$WORK/scripts/rl_estimate.py" "$CKPT" | tee "$CKPT/estimate.json"; exit 0; }
  echo "== attempt $i $(date -u +%FT%TZ)" | tee -a "$CKPT/attempts.log"
  if [ "${1:-}" = --smoke ]; then
    timeout 1500 /workspace/venv/bin/python "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$CKPT" --smoke 2>&1 | tee -a "$CKPT/train.log"
  else
    /workspace/venv/bin/python "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$CKPT" 2>&1 | tee -a "$CKPT/train.log"
  fi
  sleep 10
done
[ -f "$CKPT/DONE" ] || { echo "not done after $MAX_RESTARTS attempts: see $CKPT/train.log"; exit 1; }
