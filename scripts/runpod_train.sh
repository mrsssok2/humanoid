#!/usr/bin/env bash
# RL phase 2 on RunPod (A100 Community for stage 2). BUDGET RULE (user, 2026-11-29): SHARED cloud hard cap Rs 1000;
# prefer Rs 0 (Colab free for debug + smoke). Every rented minute needs the USER's OK for a rupee amount - including
# the speed test. Claude never rents, starts or approves anything; the user runs these commands.
#
#   1. speed test (~15 min of training + setup) on the GPU you would rent:
#        bash scripts/runpod_train.sh --stage 2 --speed-test --approved-inr N --spent-inr S
#      -> $CKPT_speed/estimate.json with the measured steps/s and the steps that fit 3 h / 4 h / 5 h, in rupees.
#   2. the user picks ONE size (3-5 h) and approves its rupee amount; then:
#        bash scripts/runpod_train.sh --stage 2 --full --timesteps T --approved-inr N --spent-inr S
#      refused unless: a speed-test estimate from the SAME GPU type exists, T fits the approved hours at the measured rate,
#      the approved amount covers it, and approved + already spent <= Rs 1000.
# Resumable (re-run the same command; continues from the newest checkpoint on the network volume). STOP THE POD after.
#   env: CKPT (default /workspace/rl_runs/stage<N>), REPO_URL, BRANCH, INR_PER_H (the pod's price, required for paid modes),
#        WARM_START (stage 2: the stage-1 run dir; default /workspace/rl_runs/stage1), BASE_VARIANT (its stage-1
#        variant, checked against its DONE; default v4a),
#        BANK (stage 2: training motion bank npz; default /workspace/rl_runs/banks/train.npz)
set -uo pipefail
REPO_URL=${REPO_URL:-https://github.com/mrsssok2/humanoid.git}
BRANCH=${BRANCH:-master}
CAP_INR=1000
STAGE="" MODE="" APPROVED="" SPENT="" TIMESTEPS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --stage) STAGE=$2; shift 2 ;;
    --speed-test|--smoke) MODE=speed; shift ;;
    --full) MODE=full; shift ;;
    --approved-inr) APPROVED=$2; shift 2 ;;
    --spent-inr) SPENT=$2; shift 2 ;;
    --timesteps) TIMESTEPS=$2; shift 2 ;;
    *) echo "unknown argument $1 (see the header)"; exit 2 ;;
  esac
done
die() { echo "refusing: $*"; exit 2; }
[ "$STAGE" = 1 ] || [ "$STAGE" = 2 ] || die "give --stage 1 or --stage 2"
[ -n "$MODE" ] || die "give --speed-test or --full"
[ -n "$APPROVED" ] || die "no --approved-inr: every paid minute needs the user's OK for a rupee amount"
[ -n "$SPENT" ] || die "no --spent-inr: say how much of the shared Rs $CAP_INR cap is already spent (0 if nothing)"
[ -n "${INR_PER_H:-}" ] || die "set INR_PER_H to this pod's current price in rupees per hour"
python3 - "$APPROVED" "$SPENT" "$CAP_INR" <<'PY' || exit 2
import sys
a, s, cap = map(float, sys.argv[1:])
if a + s > cap:
    sys.exit(f"refusing: approved Rs {a:.0f} + already spent Rs {s:.0f} > shared cap Rs {cap:.0f}")
PY
TRAIN=scripts/rl_train_stage${STAGE}.py
BASE=$(realpath -m "${CKPT:-/workspace/rl_runs/stage${STAGE}}")        # absolute (INC-0051)
WORK=/workspace/humanoid
[ -d "$WORK/.git" ] || git clone --depth 1 -b "$BRANCH" "$REPO_URL" "$WORK"
git -C "$WORK" pull --ff-only || true
[ -f "$WORK/$TRAIN" ] || die "$TRAIN does not exist yet (stage-2 trainer not built)"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
EXTRA=()
if [ "$STAGE" = 2 ]; then
  BANK=${BANK:-/workspace/rl_runs/banks/train.npz}
  [ -s "$BANK" ] || die "no training motion bank at $BANK (build it first: scripts/build_motion_bank.py --split train --fetch)"
  EXTRA+=(--warm-start "$(realpath "${WARM_START:-/workspace/rl_runs/stage1}")" --bank "$(realpath "$BANK")"
          --base-variant "${BASE_VARIANT:-v4a}")
fi

if [ "$MODE" = speed ]; then
  CKPT=${BASE}_speed
  # the speed test itself: ~15 min training + ~10 min setup -> must fit the approved amount
  python3 - "$APPROVED" "$INR_PER_H" <<'PY' || exit 2
import sys
a, p = map(float, sys.argv[1:])
need = 0.5 * p                       # 30 min billed, to be safe
if need > a:
    sys.exit(f"refusing: a speed test bills ~0.5 h = Rs {need:.0f} at Rs {p:.0f}/h > approved Rs {a:.0f}")
print(f"speed test: ~0.5 h ~ Rs {need:.0f} (approved Rs {a:.0f})")
PY
  ARGS=(--smoke "${EXTRA[@]}")
  WALL=1500
else
  CKPT=$BASE
  EST=${BASE}_speed/estimate.json
  [ -n "$TIMESTEPS" ] || die "give --timesteps (from the speed test's sized_runs)"
  [ -s "$EST" ] || die "no speed-test estimate at $EST (run --speed-test on this GPU type first)"
  python3 - "$EST" "$GPU" "$TIMESTEPS" "$APPROVED" "$INR_PER_H" <<'PY' || exit 2
import json, sys
e = json.load(open(sys.argv[1])); gpu, T, a, p = sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
if e.get("gpu", "").split(",")[0].strip() != gpu.strip():
    sys.exit(f"refusing: the estimate was measured on {e.get('gpu')!r}, this pod is {gpu!r}")
h = (T / e["steps_per_s"] + e["compile_s"] + 600.0) / 3600.0
cost = h * p
print(f"full run: {T:,.0f} steps at {e['steps_per_s']:,.0f} steps/s = {h:.2f} h = Rs {cost:.0f} (approved Rs {a:.0f})")
if not 3.0 <= h <= 5.0:
    sys.exit(f"refusing: {h:.2f} h is outside the agreed 3-5 h window")
if cost > a:
    sys.exit(f"refusing: Rs {cost:.0f} > approved Rs {a:.0f}")
PY
  ARGS=(--timesteps "$TIMESTEPS" "${EXTRA[@]}")
  WALL=$((6 * 3600))                  # hard stop at 6 h whatever happens (the pod keeps billing until you stop it)
fi

mkdir -p "$CKPT"
git -C "$WORK" rev-parse HEAD > "$CKPT/repo_commit.txt"
echo "$GPU" > "$CKPT/gpu.txt"
[ -d /workspace/venv ] || python3 -m venv /workspace/venv
/workspace/venv/bin/pip install -q -r "$WORK/requirements-train.txt"
/workspace/venv/bin/pip freeze > "$CKPT/pip_freeze.txt"
START=$(date +%s)
for i in 1 2 3; do
  [ -f "$CKPT/DONE" ] && break
  LEFT=$((WALL - ($(date +%s) - START)))
  [ "$LEFT" -gt 60 ] || { echo "wall-clock limit reached"; break; }
  echo "== attempt $i $(date -u +%FT%TZ)" | tee -a "$CKPT/attempts.log"
  timeout "$LEFT" /workspace/venv/bin/python "$WORK/$TRAIN" --ckpt-dir "$CKPT" "${ARGS[@]}" 2>&1 | tee -a "$CKPT/train.log"
  sleep 10
done
/workspace/venv/bin/python "$WORK/scripts/rl_check_run.py" "$CKPT" || true
if [ "$MODE" = speed ]; then
  /workspace/venv/bin/python "$WORK/scripts/rl_estimate.py" "$CKPT" --inr-per-h "$INR_PER_H" --cap-inr "$CAP_INR" \
    --spent-inr "$SPENT" --hours 3 4 5 | tee "$CKPT/estimate.json"
  echo ">>> Speed test done. Send estimate.json to the user; WAIT for an OK. STOP THE POD NOW (it bills while idle). <<<"
else
  echo ">>> Full run finished or stopped. STOP THE POD NOW. Then check: python scripts/rl_check_run.py $CKPT <<<"
fi
