#!/usr/bin/env bash
# Stage-1 run on a rented GPU box (after scripts/cloud_setup.sh). The box bills from the moment it starts:
#   bash ~/humanoid/scripts/cloud_run_stage1.sh --variant v2 --price-per-h PRICE [--currency INR] [--init-from DIR]
#        [--target-steps 200e6] [--num-envs 4096] [--yes]
#  1. SPEED TEST (~2 min of training + JIT compile, same --num-envs as the full run): MEASURED env steps/s.
#  2. Prints measured steps/s, projected hours for --target-steps and projected cost = hours x --price-per-h
#     (nothing is projected without the measurement). Then ASKS before the full run (unless --yes).
#  3. Full run -> ~/runs/stage1_<variant> (checkpoints per eval, resumable: re-run this script; it continues).
#  4. Run health check, DEV eval (tunable set); the pre-registered HELD-OUT eval only if DEV passes (or --heldout-anyway).
#  5. ~/runs/stage1_<variant>.tar.gz to download (scp / the provider's file browser). STOP THE INSTANCE afterwards.
# --init-from DIR: fine-tune from a previous stage-1 run folder uploaded to the box (e.g. the v1 Colab run: stage1/).
set -uo pipefail
WORK=${WORK:-$HOME/humanoid}
VENV=${VENV:-$HOME/humanoid-venv}
PY="$VENV/bin/python"
VARIANT=v2 PRICE="" CURRENCY=INR INIT="" TARGET=200e6 NENV=4096 YES=0 HELDOUT_ANYWAY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --variant) VARIANT=$2; shift 2 ;;
    --price-per-h) PRICE=$2; shift 2 ;;
    --currency) CURRENCY=$2; shift 2 ;;
    --init-from) INIT=$2; shift 2 ;;
    --target-steps) TARGET=$2; shift 2 ;;
    --num-envs) NENV=$2; shift 2 ;;
    --yes) YES=1; shift ;;
    --heldout-anyway) HELDOUT_ANYWAY=1; shift ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
[ -x "$PY" ] || { echo "run scripts/cloud_setup.sh first"; exit 2; }
[ -n "$PRICE" ] || { echo "give --price-per-h (this instance's current price) - needed to project the cost"; exit 2; }
RUN=$HOME/runs/stage1_$VARIANT
SPEED=$HOME/runs/stage1_${VARIANT}_speedtest
INIT_ARG=()
if [ -n "$INIT" ]; then                       # absolute (orbax refuses relative checkpoint paths: INC-0051)
  INIT=$(realpath "$INIT") || { echo "--init-from: $INIT not found"; exit 2; }
  INIT_ARG=(--init-from "$INIT")
fi
mkdir -p "$RUN" "$SPEED"
git -C "$WORK" rev-parse HEAD | tee "$RUN/repo_commit.txt" > "$SPEED/repo_commit.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$RUN/gpu.txt" > "$SPEED/gpu.txt"

# 1. speed test (skipped when the full run already started: resume)
if [ ! -d "$RUN/s000" ]; then
  echo "== speed test: ~2 min of training at $NENV envs (plus JIT compile) =="
  rm -rf "$SPEED"/s0* "$SPEED/progress.jsonl" "$SPEED/DONE"
  timeout 1200 "$PY" "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$SPEED" --smoke --timesteps 3000000 \
    --num-envs "$NENV" --variant "$VARIANT" 2>&1 | tee "$SPEED/train.log" | grep -E '^\{"env"|"step"' | cut -c1-160
  "$PY" "$WORK/scripts/rl_estimate.py" "$SPEED" --target "$TARGET" > "$SPEED/estimate.json" \
    || { echo ">>> speed test did not produce >= 3 evaluations: see $SPEED/train.log <<<"; exit 1; }
  "$PY" - "$SPEED/estimate.json" "$PRICE" "$CURRENCY" "$TARGET" <<'PY'
import json, sys
e = json.load(open(sys.argv[1])); price, cur, target = float(sys.argv[2]), sys.argv[3], float(sys.argv[4])
h = e["gpu_hours"]
print(f"\nMEASURED on {e['gpu']}: {e['steps_per_s']:,.0f} env steps/s (compile {e['compile_s']:.0f} s)")
print(f"PROJECTED full run: {target:,.0f} steps = {h:.2f} h (incl. ~10 min setup/compile) = {h * price:,.0f} {cur} "
      f"at {price:g} {cur}/h  (+ the time already used for setup and this test)")
PY
  if [ "$YES" != 1 ]; then
    read -r -p "Start the full run now? [y/N] " ans
    [ "$ans" = y ] || [ "$ans" = Y ] || { echo "not started. STOP THE INSTANCE if you are done."; exit 0; }
  fi
fi

# 2. full run (resumable)
"$PY" "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$RUN" --num-envs "$NENV" --timesteps "${TARGET%.*}" \
  --variant "$VARIANT" "${INIT_ARG[@]}" 2>&1 | tee -a "$RUN/train.log" | grep -E '^\{"env"|"step"|exported|Error' | cut -c1-160
"$PY" "$WORK/scripts/rl_check_run.py" "$RUN" | tee "$RUN/check.txt"
[ -f "$RUN/DONE" ] || { echo ">>> not finished: re-run this script to resume <<<"; exit 1; }

# 3. DEV eval first; held-out only if DEV passes (one shot at the held-out set per candidate)
"$PY" "$WORK/scripts/rl_eval_stage1.py" "$RUN/eval_dev" --dev --variant "$VARIANT" --policy "$RUN/export/policy.json" \
  2>&1 | grep -v "solver iterations\|warn_overflow\|linesearch" | tee "$RUN/eval_dev.log" | tail -12
if grep -q "DEV PASS\|DEV PARTIAL-PASS" "$RUN/eval_dev.log" || [ "$HELDOUT_ANYWAY" = 1 ]; then
  "$PY" "$WORK/scripts/rl_eval_stage1.py" "$RUN/eval_heldout" --variant "$VARIANT" --policy "$RUN/export/policy.json" \
    2>&1 | grep -v "solver iterations\|warn_overflow\|linesearch" | tee "$RUN/eval_heldout.log" | tail -12
else
  echo ">>> DEV eval did not pass: held-out eval NOT run (keep it for a candidate that passes DEV) <<<"
fi
tar -czf "$RUN.tar.gz" -C "$(dirname "$RUN")" "$(basename "$RUN")" "$(basename "$SPEED")"
echo ">>> download $RUN.tar.gz, then STOP THE INSTANCE (it bills until stopped) <<<"
