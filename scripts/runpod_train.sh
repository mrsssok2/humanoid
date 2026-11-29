#!/usr/bin/env bash
# RL phase 2 stage 1 (legs-only, G1LegsFlat) on RunPod - the FINAL run only, and only if Colab free is too slow.
# BUDGET RULE (user, 2026-11-29): cloud hard cap Rs 1000; prefer Rs 0. A paid run needs:
#   1. a measured smoke run ON THIS GPU:   bash scripts/runpod_train.sh --smoke     (~15-25 min; costs a few rupees)
#   2. the estimate:                        python scripts/rl_estimate.py $CKPT_smoke --inr-per-h PRICE --cap-inr 1000
#   3. the USER's explicit OK for an amount: bash scripts/runpod_train.sh --approved-inr N   (N <= 1000, >= estimate)
# Claude never starts step 1 or 3 on its own. Resumable: re-run, training continues from the newest checkpoint.
#   env: CKPT (default /workspace/rl_runs/stage1), REPO_URL, BRANCH, INR_PER_H (price used in the estimate)
# Put CKPT on the pod's NETWORK VOLUME (/workspace) so it survives restarts. STOP THE POD when it finishes.
set -uo pipefail
REPO_URL=${REPO_URL:-https://github.com/mrsssok2/humanoid.git}
BRANCH=${BRANCH:-master}
CAP_INR=1000
MODE=${1:-}
BASE=${CKPT:-/workspace/rl_runs/stage1}
if [ "$MODE" = --smoke ]; then
  CKPT=${BASE}_smoke
elif [ "$MODE" = --approved-inr ]; then
  APPROVED=${2:?give the rupee amount the user approved}
  CKPT=$BASE
  EST=${BASE}_smoke/estimate.json
  [ -s "$EST" ] || { echo "refusing: no measured estimate at $EST (run --smoke, then rl_estimate.py --inr-per-h)"; exit 2; }
  python3 - "$EST" "$APPROVED" "$CAP_INR" <<'PY' || exit 2
import json, sys
e = json.load(open(sys.argv[1])); ok_amt, cap = float(sys.argv[2]), float(sys.argv[3])
if "inr" not in e:
    sys.exit("refusing: the estimate has no rupee cost (re-run rl_estimate.py with --inr-per-h)")
if ok_amt > cap:
    sys.exit(f"refusing: approved Rs {ok_amt:.0f} is above the hard cap Rs {cap:.0f}")
if e["inr"] > ok_amt:
    sys.exit(f"refusing: estimate Rs {e['inr']:.0f} is above the approved Rs {ok_amt:.0f}")
print(f"approved Rs {ok_amt:.0f}; estimate Rs {e['inr']:.0f} ({e['gpu_hours']:.1f} GPU-h at Rs {e['inr_per_h']}/h)")
PY
else
  echo "usage: $0 --smoke | --approved-inr N   (see the header: paid runs need the user's OK)"; exit 2
fi
WORK=/workspace/humanoid
MAX_RESTARTS=${MAX_RESTARTS:-5}
mkdir -p "$CKPT"
[ -d "$WORK/.git" ] || git clone --depth 1 -b "$BRANCH" "$REPO_URL" "$WORK"
git -C "$WORK" pull --ff-only || true
git -C "$WORK" rev-parse HEAD > "$CKPT/repo_commit.txt"
[ -d /workspace/venv ] || python3 -m venv /workspace/venv
/workspace/venv/bin/pip install -q -r "$WORK/requirements-train.txt"
/workspace/venv/bin/pip freeze > "$CKPT/pip_freeze.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$CKPT/gpu.txt"
for i in $(seq 1 "$MAX_RESTARTS"); do
  if [ -f "$CKPT/DONE" ]; then
    echo "done: $CKPT/DONE"
    if [ "$MODE" = --smoke ]; then
      /workspace/venv/bin/python "$WORK/scripts/rl_estimate.py" "$CKPT" --cap-inr "$CAP_INR" \
        ${INR_PER_H:+--inr-per-h "$INR_PER_H"} | tee "$CKPT/estimate.json"
      echo "Smoke done. Send estimate.json to the user and WAIT for an OK before any full run. Stop the pod now."
    fi
    exit 0
  fi
  echo "== attempt $i $(date -u +%FT%TZ)" | tee -a "$CKPT/attempts.log"
  if [ "$MODE" = --smoke ]; then
    timeout 1500 /workspace/venv/bin/python "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$CKPT" --smoke 2>&1 | tee -a "$CKPT/train.log"
  else
    /workspace/venv/bin/python "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$CKPT" 2>&1 | tee -a "$CKPT/train.log"
  fi
  sleep 10
done
[ -f "$CKPT/DONE" ] || { echo "not done after $MAX_RESTARTS attempts: see $CKPT/train.log"; exit 1; }
