#!/usr/bin/env bash
# Stage-1 run on a rented GPU box (after scripts/cloud_setup.sh). The box bills from the moment it starts:
#   bash ~/humanoid/scripts/cloud_run_stage1.sh --price-per-h PRICE [--currency INR|USD] [--usd-inr 93]
#        [--variant v3] [--init-from DIR] [--target-steps 120e6] [--num-envs 4096] [--spent-inr 0] [--yes] [--heldout]
#  0. PRE-FLIGHT (seconds, before any training): --init-from resolves to a checkpoint (a run folder -> its newest
#     checkpoint, OR one checkpoint folder such as an uploaded 000121405440/), it LOADS, and its observation size
#     matches the env of --variant. A bad upload fails here, not after hours.
#  1. SPEED TEST (~2 min of training + JIT compile, same --num-envs as the full run): MEASURED env steps/s.
#  2. Prints measured steps/s, projected hours for --target-steps and projected cost = hours x --price-per-h
#     (nothing is projected without the measurement). Then ASKS before the full run (unless --yes).
#  3. Full run -> BASE/runs/stage1_<variant> (checkpoints per eval, resumable: re-run this script; it continues).
#  4. Run health check, DEV eval (tunable set). The pre-registered HELD-OUT eval runs ONLY with --heldout AND a DEV
#     pass (default: DEV only - the held-out set is used once, after the DEV result has been reviewed).
# Cost guard: projected cost is converted to INR (--usd-inr) and compared with the SHARED cap Rs 1000 - --spent-inr;
# over the cap the script stops (no flag overrides it: change the plan, not the guard).
#  5. BASE/runs/stage1_<variant>.tar.gz to download (scp / the JupyterLab file browser: right-click > Download), then
#     DESTROY / DELETE THE INSTANCE (Vast.ai and E2E TIR: a stopped instance still bills for its disk).
# BASE = the persistent disk, as cloud_setup.sh chose it (/home/jovyan on Jupyter containers such as E2E TIR, else $HOME).
# --currency INR (default): --price-per-h is already rupees, no conversion. USD: converted with --usd-inr.
# --init-from DIR: fine-tune from a previous stage-1 run folder uploaded to the box (e.g. the v1 Colab run: stage1/).
set -uo pipefail
if [ -z "${BASE:-}" ]; then
  if [ -d /home/jovyan ] && [ -w /home/jovyan ]; then BASE=/home/jovyan; else BASE=$HOME; fi
fi
WORK=${WORK:-$BASE/humanoid}
VENV=${VENV:-$BASE/humanoid-venv}
# the environment cloud_setup.sh verified the GPU with (LD_LIBRARY_PATH, no user site, no PYTHONPATH)
if [ -f "$VENV/humanoid_env.sh" ]; then . "$VENV/humanoid_env.sh"; fi
PY="$VENV/bin/python"
VARIANT=v3 PRICE="" CURRENCY=INR USD_INR=93 INIT="" TARGET=120e6 NENV=4096 YES=0 HELDOUT=0 SPENT_INR=0 CAP_INR=1000
while [ $# -gt 0 ]; do
  case "$1" in
    --variant) VARIANT=$2; shift 2 ;;
    --price-per-h) PRICE=$2; shift 2 ;;
    --currency) CURRENCY=$2; shift 2 ;;
    --init-from) INIT=$2; shift 2 ;;
    --target-steps) TARGET=$2; shift 2 ;;
    --num-envs) NENV=$2; shift 2 ;;
    --yes) YES=1; shift ;;
    --heldout) HELDOUT=1; shift ;;
    --usd-inr) USD_INR=$2; shift 2 ;;
    --spent-inr) SPENT_INR=$2; shift 2 ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
[ -x "$PY" ] || { echo "run scripts/cloud_setup.sh first"; exit 2; }
[ -n "$PRICE" ] || { echo "give --price-per-h (this instance's current price) - needed to project the cost"; exit 2; }
RUN=$BASE/runs/stage1_$VARIANT
SPEED=$BASE/runs/stage1_${VARIANT}_speedtest
case "$(echo "$CURRENCY" | tr a-z A-Z)" in INR|USD) ;; *) echo "--currency must be INR or USD"; exit 2 ;; esac
INIT_ARG=()
if [ -n "$INIT" ]; then                       # absolute (orbax refuses relative checkpoint paths: INC-0051)
  INIT=$(realpath "$INIT") || { echo "--init-from: $INIT not found"; exit 2; }
  INIT_ARG=(--init-from "$INIT")
fi
# 0. pre-flight: the warm-start checkpoint resolves, loads, and fits this variant's observation (seconds; nothing trained)
if [ -n "$INIT" ]; then
  "$PY" - "$WORK" "$INIT" "$VARIANT" <<'PY' || { echo ">>> PRE-FLIGHT FAILED: fix --init-from before renting more time <<<"; exit 2; }
import importlib.util, sys
work, init, variant = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("t", f"{work}/scripts/rl_train_stage1.py")
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
t.jax_compat()
ck = t.newest_checkpoint(init)
if not ck:
    sys.exit(f"no checkpoint under {init} (upload the folder that contains _CHECKPOINT_METADATA, or a run folder with s000/)")
from brax.training import checkpoint
norm = checkpoint.load(ck)[0]
mean = norm.mean["state"] if isinstance(norm.mean, dict) else norm.mean
sys.path[:0] = [f"{work}/src/{p}" for p in ("humanoid_rl", "humanoid_common", "humanoid_safety")]
from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config
import jax
n_env = G1LegsJoystick(config=default_config(variant)).reset(jax.random.PRNGKey(0)).obs["state"].shape[-1]
print(f"pre-flight OK: {ck} loads, obs {mean.shape[-1]} = env {n_env} ({variant})")
if mean.shape[-1] != n_env:
    sys.exit(f"observation size {mean.shape[-1]} != {n_env}: this checkpoint cannot warm-start --variant {variant}")
PY
fi
mkdir -p "$RUN" "$SPEED"
{ git -C "$WORK" rev-parse HEAD 2>/dev/null || cat "$WORK/REPO_FROM_TARBALL"; } | tee "$RUN/repo_commit.txt" > "$SPEED/repo_commit.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$RUN/gpu.txt" > "$SPEED/gpu.txt"

# 1. speed test (skipped when the full run already started: resume)
if [ ! -d "$RUN/s000" ]; then
  echo "== speed test: ~2 min of training at $NENV envs (plus JIT compile) =="
  rm -rf "$SPEED"/s0* "$SPEED/progress.jsonl" "$SPEED/DONE"
  timeout 1200 "$PY" "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$SPEED" --smoke --timesteps 3000000 \
    --num-envs "$NENV" --variant "$VARIANT" 2>&1 | tee "$SPEED/train.log" | grep -E '^\{"env"|step.: [0-9]' | cut -c1-160
  "$PY" "$WORK/scripts/rl_estimate.py" "$SPEED" --target "$TARGET" > "$SPEED/estimate.json" \
    || { echo ">>> speed test did not produce >= 3 evaluations: see $SPEED/train.log <<<"; exit 1; }
  "$PY" "$WORK/scripts/cloud_cost.py" "$SPEED/estimate.json" --price-per-h "$PRICE" --currency "$CURRENCY" \
    --target "$TARGET" --usd-inr "$USD_INR" --cap-inr "$CAP_INR" --spent-inr "$SPENT_INR" | tee "$SPEED/cost.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || exit 1
  if [ "$YES" != 1 ]; then
    read -r -p "Start the full run now? [y/N] " ans
    [ "$ans" = y ] || [ "$ans" = Y ] || { echo "not started. DESTROY / DELETE THE INSTANCE if you are done (stopped instances still bill for disk)."; exit 0; }
  fi
fi

# 2. full run (resumable)
"$PY" "$WORK/scripts/rl_train_stage1.py" --ckpt-dir "$RUN" --num-envs "$NENV" --timesteps "${TARGET%.*}" \
  --variant "$VARIANT" "${INIT_ARG[@]}" 2>&1 | tee -a "$RUN/train.log" | grep -E '^\{"env"|step.: [0-9]|exported|Error' | cut -c1-160
"$PY" "$WORK/scripts/rl_check_run.py" "$RUN" | tee "$RUN/check.txt"
[ -f "$RUN/DONE" ] || { echo ">>> not finished: re-run this script to resume <<<"; exit 1; }

# 3. DEV eval first; held-out only if DEV passes (one shot at the held-out set per candidate)
"$PY" "$WORK/scripts/rl_eval_stage1.py" "$RUN/eval_dev" --dev --variant "$VARIANT" --policy "$RUN/export/policy.json" \
  2>&1 | grep -v "solver iterations\|warn_overflow\|linesearch" | tee "$RUN/eval_dev.log" | tail -12
if [ "$HELDOUT" = 1 ] && grep -q "DEV PASS\|DEV PARTIAL-PASS" "$RUN/eval_dev.log"; then
  "$PY" "$WORK/scripts/rl_eval_stage1.py" "$RUN/eval_heldout" --variant "$VARIANT" --policy "$RUN/export/policy.json" \
    2>&1 | grep -v "solver iterations\|warn_overflow\|linesearch" | tee "$RUN/eval_heldout.log" | tail -12
else
  echo ">>> held-out eval NOT run (DEV only unless --heldout and DEV passes): send the DEV result for review first <<<"
fi
tar -czf "$RUN.tar.gz" -C "$(dirname "$RUN")" "$(basename "$RUN")" "$(basename "$SPEED")"
echo ">>> download $RUN.tar.gz, check it opens locally, then DESTROY / DELETE THE INSTANCE (stopped still bills for disk; delete removes everything on it) <<<"
