#!/usr/bin/env bash
# Upload pack for stage-2 round 2 = p021M fine-tuned UNDER the safety gate (plan section 29, INC-0071). Run locally;
# uploads NOTHING.   scripts/pack_stage2_round2.sh [V7_NAME V7_VARIANT V7_RUN_DIR V7_CKPT]
#   -> rl_runs/upload/stage2_round2_pack.tar.gz + .sha256 (git-ignored: contains weights)
# Contents: v4a_run/ (stage-1 DONE + the judged checkpoint 000006389760: --warm, base-variant check),
#           p021M_run/ (stage-2 DONE + s000/000021790720 = the fine-tune start + export/policy.json = the baseline),
#           optional v7_run/ (ONLY a checkpoint section 27 found ELIGIBLE: arm R2b), CKPT_SHA256SUMS, PACK.txt.
# The banks are NOT in it: upload the existing stage2_banks_v4a.tar.gz (sha256 6226439c...) next to it (--banks).
# Refuses when the tree is dirty, HEAD is not on origin/master, or HEAD lacks the round-2 code.
set -euo pipefail
cd "$(dirname "$0")/.."
V4A=rl_runs/review/sweep_v4a_v4b_v4c_20261201T071853/sweep_v4a_v4b_v4c/full_v4a
V4A_CK=000006389760
P021=rl_runs/stage2_final_20261201/stage2_v4a/pilot20m_scb
P021_CK=000021790720
OUT=rl_runs/upload/stage2_round2_pack.tar.gz
BANKS_SHA=6226439cc676c24a4ac74303b5645fc708ff094db76e84736afe91043ffd8a91
[ -d "$V4A/s000/$V4A_CK" ] && grep -q "/$V4A_CK\"" "$V4A/DONE" || { echo "v4a warm start $V4A_CK missing / not exported"; exit 1; }
[ -d "$P021/s000/$P021_CK" ] && [ -f "$P021/export/policy.json" ] && grep -q '"base_variant": "v4a"' "$P021/DONE" \
  || { echo "p021M checkpoint / export / DONE missing"; exit 1; }
grep -q -- "--gate-in-env" scripts/rl_train_stage2.py && grep -q -- "--gate-in-env" scripts/rl_eval_stage2.py \
  && grep -q "gate=0.0" src/humanoid_rl/humanoid_rl/train/g1_track_env.py \
  || { echo "HEAD lacks the round-2 code (env / trainer / eval --gate-in-env): commit it first"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "working tree dirty: commit first"; exit 1; }
git fetch -q origin
HEAD=$(git rev-parse HEAD)
git merge-base --is-ancestor "$HEAD" origin/master || { echo "HEAD $HEAD is not on origin/master: push first"; exit 1; }
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
P=$TMP/stage2_round2_pack
mkdir -p "$P/v4a_run/s000" "$P/p021M_run/s000" "$P/p021M_run/export"
cp -a "$V4A/s000/$V4A_CK" "$P/v4a_run/s000/" && cp "$V4A/DONE" "$P/v4a_run/DONE"
cp -a "$P021/s000/$P021_CK" "$P/p021M_run/s000/" && cp "$P021/DONE" "$P/p021M_run/DONE"
cp "$P021/export/policy.json" "$P/p021M_run/export/"
R2B=""
if [ $# -ge 4 ]; then       # arm R2b: only a section-27 ELIGIBLE stage-1 checkpoint
  NAME=$1 VAR=$2 RUN=$3 CK=$4
  grep -q "\"eligible\": true" rl_runs/review/v7_20261202/stage2_dev/VERDICT.json 2>/dev/null \
    && grep -q "\"winner\": \"$NAME\"" rl_runs/review/v7_20261202/stage2_dev/VERDICT.json \
    || { echo "$NAME is not the section-27 eligible winner (VERDICT.json): R2b not packed"; exit 1; }
  mkdir -p "$P/v7_run/s000"
  cp -a "$RUN/s000/$CK" "$P/v7_run/s000/"
  .venv/bin/python - "$RUN/DONE" "$P/v7_run/DONE" "$CK" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d["exported_from"] = "s000/" + sys.argv[3]     # the eligible checkpoint is the warm start
json.dump(d, open(sys.argv[2], "w"))
PY
  R2B="$NAME ($VAR, $CK)"
fi
( cd "$P" && find . -type f ! -name CKPT_SHA256SUMS | sort | xargs sha256sum > "$TMP/sums" && mv "$TMP/sums" CKPT_SHA256SUMS )
INIT='~/stage2_round2_pack/p021M_run/s000/'$P021_CK
cat > "$P/PACK.txt" <<EOF
stage-2 round 2 pack (p021M fine-tuned UNDER the safety gate; plan section 29, INC-0071), built $(date -u +%FT%TZ)
repo commit (the box must run exactly this): $HEAD
fine-tune start: p021M = pilot20m_scb s000/$P021_CK (its export/policy.json = the baseline B, evaluated under the gate)
stage-1 warm start (base-variant check only): full_v4a $V4A_CK
arm R2b: ${R2B:-not packed (section 27 found no eligible v7 checkpoint, or it was not given)}
banks: upload stage2_banks_v4a.tar.gz too (sha256 $BANKS_SHA)
decision rule: docs/rl_phase2_plan.md section 29 (pre-registered); DEV only on the box

Vast box: RTX 4090 24 GB, CUDA driver >= 13.0 (filter 'max CUDA' >= 13.0; cloud_preflight.py refuses less),
>= 16 vCPU, >= 32 GB RAM, >= 60 GB disk, reliability >= 98 %.
  pip install -q gdown
  gdown --id <FILE_ID_PACK>  -O ~/stage2_round2_pack.tar.gz
  gdown --id <FILE_ID_BANKS> -O ~/stage2_banks_v4a.tar.gz
  echo "<pack sha256 from stage2_round2_pack.tar.gz.sha256>  stage2_round2_pack.tar.gz" | (cd ~ && sha256sum -c)
  echo "$BANKS_SHA  stage2_banks_v4a.tar.gz" | (cd ~ && sha256sum -c)
  tar -xzf ~/stage2_round2_pack.tar.gz -C ~ && (cd ~/stage2_round2_pack && sha256sum -c CKPT_SHA256SUMS)
  curl -fsSL https://raw.githubusercontent.com/mrsssok2/humanoid/$HEAD/scripts/cloud_setup.sh | bash   # repo, venv, GPU check
  git -C ~/humanoid fetch -q --depth 1 origin $HEAD && git -C ~/humanoid checkout -q $HEAD
  # arm R2a (p021M + gate, 20M); tmux recommended (resumable: re-run the same line after a disconnect)
  bash ~/humanoid/scripts/cloud_run_stage2.sh --tag r2 --base-variant v4a --warm ~/stage2_round2_pack/v4a_run \\
       --init-stage2 $INIT --gate-in-env --root-track --speed-cap-bounded \\
       --banks ~/stage2_banks_v4a.tar.gz --target-steps 20e6 --num-envs 4096 \\
       --price-per-h <USD/h shown by Vast> --currency USD --usd-inr <today> --spent-inr <actual Rs spent so far>
  -> cloud_preflight (driver, GPU physics) -> warm / init / bank checks -> step-0 = p021M UNDER the gate on full DEV
     (baseline B) -> 5M smoke + partial DEV -> [y/N] (section 29 stop rule) -> speed test -> MEASURED cost vs the cap
     -> [y/N] -> 20M fine-tune -> full DEV under the gate.
  -> download ~/runs/stage2_v4a_r2.tar.gz, sha256 it, check it opens locally, then DESTROY the instance.
EOF
if [ -n "$R2B" ]; then cat >> "$P/PACK.txt" <<EOF
  # arm R2b (only with the user's OK for its own amount): the p021M recipe from the eligible stage-1 checkpoint + gate
  bash ~/humanoid/scripts/cloud_run_stage2.sh --tag r2b --base-variant $VAR --warm ~/stage2_round2_pack/v7_run \\
       --gate-in-env --root-track --speed-cap-bounded --banks ~/stage2_banks_v4a.tar.gz --target-steps 20e6 \\
       --num-envs 4096 --price-per-h <USD/h> --currency USD --usd-inr <today> --spent-inr <incl. R2a>
EOF
fi
tar -czf "$OUT" -C "$TMP" stage2_round2_pack
( cd "$(dirname "$OUT")" && sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256" )
cat "$OUT.sha256"
ls -la "$OUT"
