#!/usr/bin/env bash
# Stage 2 on ONE rented GPU box (after scripts/cloud_setup.sh), setup paid once. The box bills from the moment it starts.
#   bash ~/humanoid/scripts/cloud_run_stage2.sh --price-per-h PRICE --currency USD --warm ~/v4a_warm.tar.gz \
#        [--speed-cap-bounded] [--base-variant v4a] [--target-steps 200e6] [--num-envs 4096] [--spent-inr 46] [--usd-inr 93]
#        [--banks ~/stage2_banks_v4a.tar.gz] [--cmu ~/cmu_clips.tar.gz]
#        [--gate-in-env] [--init-stage2 ~/stage2_round2_pack/p021M_run/s000/000021790720] [--tag r2]
# --gate-in-env (default off; INC-0071): train AND evaluate every DEV stage under the live RLGate clamp + rate limit
#     (safety.yaml); the step-0 sanity also runs under it.
# --init-stage2 CKPT (default off): fine-tune from this stage-2 checkpoint (its run folder = CKPT/../.. with DONE and
#     export/policy.json); the step-0 sanity then evaluates THAT policy (the round-2 baseline), not the stage-1 export.
# --tag NAME: run folder runs/stage2_<variant>_<NAME> (keeps round 2 apart from earlier runs on a reused disk).
# --banks / --cmu (default off): REUSE what an earlier rental built (packed at the end of every run, see 5.) instead of
#     downloading + retargeting ~700 CMU clips again (~1 h on the first Vast box). Banks are checked against the current
#     motion set + DEV set (scripts/check_bank.py) before anything trains; a stale or wrong-split bank stops the script.
# Stages (RESUMABLE: re-run the same command after a disconnect; finished stages are skipped):
#  0. PRE-FLIGHT (seconds): --warm (the uploaded tarball, extracted safely, or a stage-1 run folder) has a DONE of
#     --base-variant and its judged checkpoint (DONE exported_from); the step-0 stage-2 policy is exported (stage-1 legs,
#     upper residual 0). A bad upload fails here.
#  1. BANKS: training bank (motion-set train minus the DEV set) and DEV bank; CMU clips fetched once into BASE/cmu.
#  2. STEP-0 DEV SANITY: the DEV eval of the step-0 policy (expected: no over-speed frames after the ramp-in fix).
#  3. SMOKE RUN (5M steps, warm start) + a PARTIAL DEV eval of it.
#     >>> STOP 1: asks y/N before the speed test <<<
#  4. SPEED TEST (3M steps at --num-envs) -> measured steps/s -> projected hours + cost for --target-steps, converted to
#     INR and checked against the SHARED cap Rs 1000 minus --spent-inr (over the cap the script stops; no override).
#     >>> STOP 2: asks y/N before the full run <<<   (N: re-run later with another --target-steps; done stages are skipped)
#  5. FULL RUN (resumable) + the full DEV eval. DEV only: the held-out set waits for the user's review of DEV.
#     Then BASE/runs/stage2_<variant>.tar.gz (results; no banks, no CMU files) to download, plus for the next rental
#     BASE/runs/stage2_banks_<variant>.tar.gz (train + DEV banks) and BASE/runs/cmu_clips.tar.gz (the .bvh clips);
#     then DESTROY THE INSTANCE.
# --cpu-dry-run: the same stages on CPU with toy sizes (local data/mocap/cmu clips, no fetch, --cpu-tiny, eval subsets)
#     to test this script (src/humanoid_rl/test/test_cloud_stage2.py); answers come from stdin.
set -uo pipefail
if [ -z "${BASE:-}" ]; then
  if [ -d /home/jovyan ] && [ -w /home/jovyan ]; then BASE=/home/jovyan; else BASE=$HOME; fi
fi
WORK=${WORK:-$BASE/humanoid}
VENV=${VENV:-$BASE/humanoid-venv}
if [ -f "$VENV/humanoid_env.sh" ]; then . "$VENV/humanoid_env.sh"; fi
PY="$VENV/bin/python"
PRICE="" CURRENCY=INR USD_INR=93 WARM="" VARIANT=v4a TARGET=200e6 NENV=4096 SPENT_INR=0 CAP_INR=1000 DRY=0
BANKS_TAR="" CMU_TAR="" TRAIN_EXTRA=() EVAL_EXTRA=() INIT_S2="" TAG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --price-per-h) PRICE=$2; shift 2 ;;
    --currency) CURRENCY=$2; shift 2 ;;
    --usd-inr) USD_INR=$2; shift 2 ;;
    --warm) WARM=$2; shift 2 ;;
    --base-variant) VARIANT=$2; shift 2 ;;
    --target-steps) TARGET=$2; shift 2 ;;
    --num-envs) NENV=$2; shift 2 ;;
    --spent-inr) SPENT_INR=$2; shift 2 ;;
    --cpu-dry-run) DRY=1; shift ;;
    --banks) BANKS_TAR=$2; shift 2 ;;
    --cmu) CMU_TAR=$2; shift 2 ;;
    --root-track) TRAIN_EXTRA+=(--root-track); shift ;;   # stage-2 root tracking rewards (default off)
    --root-track-linear) TRAIN_EXTRA+=(--root-track-linear); shift ;;   # linear root penalties (default off)
    --speed-cap-bounded) TRAIN_EXTRA+=(--speed-cap-bounded); shift ;;   # bounded speed-cap penalty (default off, INC-0066)
    --gate-in-env) TRAIN_EXTRA+=(--gate-in-env); EVAL_EXTRA+=(--gate-in-env); shift ;;   # live gate in the env (INC-0071)
    --init-stage2) INIT_S2=$2; shift 2 ;;   # fine-tune from a stage-2 checkpoint (default: stage-1 warm start)
    --tag) TAG=$2; shift 2 ;;
    --raw-speed-penalty) TRAIN_EXTRA+=(--raw-speed-penalty "$2"); shift 2 ;;   # round 3 (plan 30; needs --gate-in-env)
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
[ -x "$PY" ] || { echo "run scripts/cloud_setup.sh first ($PY missing)"; exit 2; }
# GPU pre-flight (driver >= 13.0, GPU backend, 3 physics steps); after the argument parse so the CPU dry run can skip it
if [ "$DRY" != 1 ]; then
  "$PY" "$WORK/scripts/cloud_preflight.py" "$VARIANT" || { echo ">>> fix the box first (driver / GPU physics) <<<"; exit 2; }
fi
[ -n "$PRICE" ] || { echo "give --price-per-h (this instance's current price) - needed to project the cost"; exit 2; }
[ -n "$WARM" ] || { echo "give --warm (the uploaded v4a_warm.tar.gz or a stage-1 run folder)"; exit 2; }
case "$(echo "$CURRENCY" | tr a-z A-Z)" in INR|USD) ;; *) echo "--currency must be INR or USD"; exit 2 ;; esac
destroy() { echo ">>> $1 - if you are done: download what you need, then DESTROY / DELETE THE INSTANCE (stopped still bills for disk) <<<"; }
S=$BASE/runs/stage2_$VARIANT${TAG:+_$TAG}
mkdir -p "$S"
# toy sizes for the CPU dry run; the real run uses the full sets
if [ "$DRY" = 1 ]; then
  TARGET=6400
  CMU=(--cmu-dir "$WORK/data/mocap/cmu" --max-per-category 1 --jobs 2)
  TINY=(--cpu-tiny)
  SMOKE=(--cpu-tiny) SPEED_ARGS=(--cpu-tiny) FULL_ARGS=(--cpu-tiny --timesteps 6400)
  EVAL_ALL=(--max-segments 2 --seeds 1) EVAL_PART=(--max-segments 2 --seeds 1)
else
  CMU=(--cmu-dir "$BASE/cmu" --fetch --jobs 16)   # 16 parallel downloads / retarget processes
  TINY=()
  SMOKE=(--smoke) SPEED_ARGS=(--smoke --timesteps 3000000) FULL_ARGS=(--timesteps "${TARGET%.*}")
  EVAL_ALL=() EVAL_PART=(--max-segments 40 --seeds 1)
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$S/gpu.txt"
fi
{ git -C "$WORK" rev-parse HEAD 2>/dev/null || cat "$WORK/REPO_FROM_TARBALL"; } > "$S/repo_commit.txt"
QUIET='solver iterations|warn_overflow|linesearch|^Module |To disable the print'
train() { "$PY" "$WORK/scripts/rl_train_stage2.py" --warm-start "$WARM_RUN" --base-variant "$VARIANT" --num-envs "$NENV" "$@"; }
train_rl() { train "$@" "${TRAIN_EXTRA[@]}"; }   # smoke / speed test / full run (not the step-0 export)
dev_eval() {  # OUT POLICY BANK extra...
  local out=$1 pol=$2 bank=$3; shift 3
  "$PY" "$WORK/scripts/rl_eval_stage2.py" "$out" --set dev --policy "$pol" --bank "$bank" --variant "$VARIANT" "$@" "${EVAL_EXTRA[@]}" \
    2>&1 | grep -Ev "$QUIET" | tee "$out.log" | grep -E "^(PASS|FAIL)|NOT RUN|rl_eval_stage2"
}

safe_untar() {  # TARBALL DEST [bvh-only]: plain files / folders, relative paths, no '..' (else nothing is extracted)
  mkdir -p "$2"
  "$PY" - "$1" "$2" "${3:-}" <<'PY'
import sys, tarfile
from pathlib import Path
src, out, bvh_only = sys.argv[1], Path(sys.argv[2]), sys.argv[3] == "bvh-only"
with tarfile.open(src) as t:
    ms = t.getmembers()
    bad = [m.name for m in ms if not (m.isfile() or m.isdir()) or m.name.startswith("/") or ".." in Path(m.name).parts
           or (bvh_only and m.isfile() and not m.name.endswith(".bvh"))]
    if bad:
        sys.exit(f"unsafe / unexpected members in {src}: {bad[:5]}")
    t.extractall(out, filter="data")
    print(f"extracted {sum(m.isfile() for m in ms)} files from {src} into {out}")
PY
}

# 0. PRE-FLIGHT: the warm start (an uploaded tarball is extracted safely)
if [ -f "$WARM" ]; then
  safe_untar "$WARM" "$S/warm" || { echo ">>> PRE-FLIGHT FAILED: bad --warm tarball <<<"; exit 2; }
  WARM_RUN=$(dirname "$(find "$S/warm" -name DONE | head -1)")
else
  WARM_RUN=$(realpath "$WARM") || { echo "--warm: $WARM not found"; exit 2; }
fi
[ -f "$WARM_RUN/DONE" ] || { echo ">>> PRE-FLIGHT FAILED: no DONE in $WARM <<<"; exit 2; }
if [ ! -f "$S/step0/WARM_EXPORT" ]; then
  train --ckpt-dir "$S/step0" --export-warm-start 2>&1 | grep -Ev "$QUIET" | tail -3
  [ -f "$S/step0/WARM_EXPORT" ] || { echo ">>> PRE-FLIGHT FAILED: the warm start does not load / does not match --base-variant $VARIANT <<<"; exit 2; }
fi
echo "pre-flight OK: $(cat "$S/step0/WARM_EXPORT")"
STEP0_POLICY="$S/step0/export/policy.json"
if [ -n "$INIT_S2" ]; then     # fine-tune start: the stage-2 checkpoint, its run's DONE + export must be there
  INIT_S2=$(realpath "$INIT_S2") || { echo ">>> PRE-FLIGHT FAILED: --init-stage2 not found <<<"; exit 2; }
  IRUN=$(dirname "$(dirname "$INIT_S2")")
  [ -f "$IRUN/DONE" ] && [ -f "$IRUN/export/policy.json" ] \
    || { echo ">>> PRE-FLIGHT FAILED: $IRUN needs DONE + export/policy.json <<<"; exit 2; }
  grep -q "\"base_variant\": \"$VARIANT\"" "$IRUN/DONE" \
    || { echo ">>> PRE-FLIGHT FAILED: --init-stage2 run is not base variant $VARIANT <<<"; exit 2; }
  TRAIN_EXTRA+=(--init-from-stage2 "$INIT_S2")
  STEP0_POLICY="$IRUN/export/policy.json"
  echo "pre-flight OK: fine-tune from $INIT_S2"
fi

# 1. BANKS (reused from an earlier rental when given: checked against the current motion set + DEV set first)
mkdir -p "$S/banks"
if [ -n "$CMU_TAR" ] && [ "$DRY" != 1 ]; then
  safe_untar "$CMU_TAR" "$BASE" bvh-only || { echo ">>> --cmu: bad tarball <<<"; exit 2; }
fi
if [ -n "$BANKS_TAR" ] && [ ! -f "$S/banks/REUSED" ]; then
  safe_untar "$BANKS_TAR" "$S/banks.reused" || { echo ">>> --banks: bad tarball <<<"; exit 2; }
  for f in train.npz train.json dev.npz dev.json; do
    src=$(find "$S/banks.reused" -name "$f" | head -1)
    [ -n "$src" ] && cp "$src" "$S/banks/$f"
  done
  rm -rf "$S/banks.reused"
  "$PY" "$WORK"/scripts/check_bank.py "$S/banks/train.npz" --split train \
    && "$PY" "$WORK"/scripts/check_bank.py "$S/banks/dev.npz" --split dev \
    || { rm -f "$S/banks/train.npz" "$S/banks/dev.npz"; echo ">>> --banks REFUSED (see above): nothing trained <<<"; exit 2; }
  echo "$BANKS_TAR" > "$S/banks/REUSED"
fi
bank() {  # NAME build_motion_bank-args...
  local name=$1; shift
  [ -f "$S/banks/$name.npz" ] && return 0
  echo "== building the $name bank =="
  "$PY" "$WORK/scripts/build_motion_bank.py" "$S/banks/$name.npz" "$@" "${CMU[@]}" 2>&1 | grep -Ev "$QUIET" \
    | tee "$S/banks/$name.log" | grep -E '"(split|segments|clips_kept|n_missing|size_mb)"'
  [ -f "$S/banks/$name.npz" ] || { echo ">>> $name bank not built: see $S/banks/$name.log <<<"; exit 1; }
}
bank train --split train
bank dev --split dev

# 2. STEP-0 DEV SANITY
if [ ! -f "$S/step0/eval_dev/result.json" ]; then
  echo "== step-0 DEV sanity: $STEP0_POLICY ${EVAL_EXTRA[*]} =="
  dev_eval "$S/step0/eval_dev" "$STEP0_POLICY" "$S/banks/dev.npz" "${EVAL_ALL[@]}"
fi

# 3. SMOKE + partial DEV
if [ ! -f "$S/smoke/DONE" ]; then
  echo "== smoke run =="
  mkdir -p "$S/smoke"
  train_rl --ckpt-dir "$S/smoke" --bank "$S/banks/train.npz" "${SMOKE[@]}" 2>&1 | grep -Ev "$QUIET" | tee -a "$S/smoke/train.log" 2>/dev/null \
    | grep -E "^\{'step'|^\{\"env\"|exported|Error" | cut -c1-200
  [ -f "$S/smoke/DONE" ] || { echo ">>> smoke run did not finish: see the output above; re-run to resume <<<"; exit 1; }
fi
if [ ! -f "$S/smoke/eval_dev_partial/result.json" ]; then
  dev_eval "$S/smoke/eval_dev_partial" "$S/smoke/export/policy.json" "$S/banks/dev.npz" "${EVAL_PART[@]}"
fi
if [ ! -f "$S/speedtest/estimate.json" ]; then
  "$PY" - "$S" <<'PY'
import json, sys
from pathlib import Path
s = Path(sys.argv[1])
rows = [json.loads(l) for l in (s / "smoke/progress.jsonl").read_text().splitlines() if l.strip()]
print("SMOKE progress:", [(r["step"], round(r.get("eval/episode_reward", float("nan")), 1), r.get("eval/level_mean")) for r in rows])
for name in ("step0/eval_dev", "smoke/eval_dev_partial"):
    r = json.loads((s / name / "result.json").read_text())
    print(f"{name}: {r['verdict']}  failed: {[k for k, v in r['checks'].items() if not v['pass']]}")
PY
  "$PY" "$WORK/scripts/stage2_stop1.py" "$S" || true      # plan 30 STOP-1 verdict (same segments); the answer is yours
  read -r -p "Continue to the speed test? [y/N] " ans
  [ "$ans" = y ] || [ "$ans" = Y ] || { destroy "stopped after the smoke run"; exit 0; }
fi

# 4. SPEED TEST -> projected cost vs the cap
if [ ! -f "$S/speedtest/estimate.json" ] || [ ! -f "$S/speedtest/cost.txt" ]; then
  echo "== speed test at $NENV envs =="
  rm -rf "$S/speedtest"
  mkdir -p "$S/speedtest"
  train_rl --ckpt-dir "$S/speedtest" --bank "$S/banks/train.npz" "${SPEED_ARGS[@]}" 2>&1 | grep -Ev "$QUIET" \
    > "$S/speedtest/train.log"
  "$PY" "$WORK/scripts/rl_estimate.py" "$S/speedtest" --target "$TARGET" > "$S/speedtest/estimate.json.tmp" \
    && mv "$S/speedtest/estimate.json.tmp" "$S/speedtest/estimate.json" \
    || { echo ">>> speed test did not produce >= 3 evaluations: see $S/speedtest/train.log <<<"; exit 1; }
fi
"$PY" "$WORK/scripts/cloud_cost.py" "$S/speedtest/estimate.json" --price-per-h "$PRICE" --currency "$CURRENCY" \
  --target "$TARGET" --usd-inr "$USD_INR" --cap-inr "$CAP_INR" --spent-inr "$SPENT_INR" --runs 1 | tee "$S/speedtest/cost.txt"
[ "${PIPESTATUS[0]}" = 0 ] || { destroy "projected cost over the cap: not started"; exit 1; }
if [ ! -d "$S/full/s000" ]; then
  read -r -p "Start the full run? [y/N] " ans
  [ "$ans" = y ] || [ "$ans" = Y ] || { destroy "full run not started (re-run with another --target-steps to re-project)"; exit 0; }
fi

# 5. FULL RUN (resumable) + full DEV eval; DEV only
mkdir -p "$S/full"
if [ ! -f "$S/full/DONE" ]; then
  train_rl --ckpt-dir "$S/full" --bank "$S/banks/train.npz" "${FULL_ARGS[@]}" 2>&1 | grep -Ev "$QUIET" | tee -a "$S/full/train.log" \
    | grep -E "^\{'step'|^\{\"env\"|exported|Error" | cut -c1-200
  [ -f "$S/full/DONE" ] || { echo ">>> full run not finished: re-run this script to resume <<<"; exit 1; }
fi
[ -f "$S/full/eval_dev/result.json" ] || dev_eval "$S/full/eval_dev" "$S/full/export/policy.json" "$S/banks/dev.npz" "${EVAL_ALL[@]}"
echo ">>> DEV only: the held-out set waits for the user's review of this DEV result <<<"
tar -czf "$S.tar.gz" -C "$(dirname "$S")" --exclude="$(basename "$S")/banks/*.npz" --exclude="$(basename "$S")/warm" \
  --exclude="$(basename "$S")/speedtest/s0*" \
  --exclude="*.bvh" "$(basename "$S")"
tar -czf "$BASE/runs/stage2_banks_$VARIANT.tar.gz" -C "$BASE/runs" "$(basename "$S")/banks/train.npz" \
  "$(basename "$S")/banks/train.json" "$(basename "$S")/banks/dev.npz" "$(basename "$S")/banks/dev.json"
[ -d "$BASE/cmu" ] && tar -czf "$BASE/runs/cmu_clips.tar.gz" -C "$BASE" cmu
ls -l "$S.tar.gz" "$BASE/runs/stage2_banks_$VARIANT.tar.gz" "$BASE/runs/cmu_clips.tar.gz" 2>/dev/null
sha256sum "$S.tar.gz" "$BASE/runs/stage2_banks_$VARIANT.tar.gz" "$BASE/runs/cmu_clips.tar.gz" 2>/dev/null
destroy "download $S.tar.gz and check it opens locally"
