#!/usr/bin/env bash
# Upload pack for stage-2 round 3 = p021M fine-tuned under the gate + raw-speed penalty (plan section 30). Run locally;
# uploads NOTHING.   scripts/pack_stage2_round2.sh [V7_NAME V7_VARIANT V7_RUN_DIR V7_CKPT]
#   -> rl_runs/upload/stage2_round3_pack.tar.gz + .sha256 (git-ignored: contains weights)
# Contents: v4a_run/ (stage-1 DONE + the judged checkpoint 000006389760: --warm, base-variant check),
#           p021M_run/ (stage-2 DONE + s000/000021790720 = the fine-tune start + export/policy.json = the baseline),
#           CKPT_SHA256SUMS, PACK.txt. No R2b arm (section 27: nothing eligible).
# The banks are NOT in it: upload the existing stage2_banks_v4a.tar.gz (sha256 6226439c...) next to it (--banks).
# Refuses when the tree is dirty, HEAD is not on origin/master, or HEAD lacks the round-2 code.
set -euo pipefail
cd "$(dirname "$0")/.."
V4A=rl_runs/review/sweep_v4a_v4b_v4c_20261201T071853/sweep_v4a_v4b_v4c/full_v4a
V4A_CK=000006389760
P021=rl_runs/stage2_final_20261201/stage2_v4a/pilot20m_scb
P021_CK=000021790720
OUT=rl_runs/upload/stage2_round3_pack.tar.gz
BANKS_SHA=6226439cc676c24a4ac74303b5645fc708ff094db76e84736afe91043ffd8a91
[ -d "$V4A/s000/$V4A_CK" ] && grep -q "/$V4A_CK\"" "$V4A/DONE" || { echo "v4a warm start $V4A_CK missing / not exported"; exit 1; }
[ -d "$P021/s000/$P021_CK" ] && [ -f "$P021/export/policy.json" ] && grep -q '"base_variant": "v4a"' "$P021/DONE" \
  || { echo "p021M checkpoint / export / DONE missing"; exit 1; }
grep -q -- "--raw-speed-penalty" scripts/rl_train_stage2.py && test -f scripts/stage2_stop1.py && grep -q -- "--gate-in-env" scripts/rl_train_stage2.py && grep -q -- "--gate-in-env" scripts/rl_eval_stage2.py \
  && grep -q "gate=0.0" src/humanoid_rl/humanoid_rl/train/g1_track_env.py \
  || { echo "HEAD lacks the round-2 code (env / trainer / eval --gate-in-env): commit it first"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "working tree dirty: commit first"; exit 1; }
git fetch -q origin
HEAD=$(git rev-parse HEAD)
git merge-base --is-ancestor "$HEAD" origin/master || { echo "HEAD $HEAD is not on origin/master: push first"; exit 1; }
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
P=$TMP/stage2_round3_pack
mkdir -p "$P/v4a_run/s000" "$P/p021M_run/s000" "$P/p021M_run/export"
cp -a "$V4A/s000/$V4A_CK" "$P/v4a_run/s000/" && cp "$V4A/DONE" "$P/v4a_run/DONE"
cp -a "$P021/s000/$P021_CK" "$P/p021M_run/s000/" && cp "$P021/DONE" "$P/p021M_run/DONE"
cp "$P021/export/policy.json" "$P/p021M_run/export/"
( cd "$P" && find . -type f ! -name CKPT_SHA256SUMS | sort | xargs sha256sum > "$TMP/sums" && mv "$TMP/sums" CKPT_SHA256SUMS )
INIT='~/stage2_round3_pack/p021M_run/s000/'$P021_CK
cat > "$P/PACK.txt" <<EOF
stage-2 round 3 pack (p021M under the gate + --raw-speed-penalty 2.0; plan section 30), built $(date -u +%FT%TZ)
repo commit (the box must run exactly this): $HEAD
fine-tune start: p021M = pilot20m_scb s000/$P021_CK (its export/policy.json = the baseline B, evaluated under the gate)
stage-1 warm start (base-variant check only): full_v4a $V4A_CK
banks: upload stage2_banks_v4a.tar.gz too (sha256 $BANKS_SHA)
decision rule: docs/rl_phase2_plan.md section 30 (pre-registered); DEV only on the box

Vast box: RTX 4090 24 GB, CUDA driver >= 13.0 (filter 'max CUDA' >= 13.0; cloud_preflight.py refuses less),
>= 16 vCPU, >= 32 GB RAM, >= 60 GB disk, reliability >= 98 %.
  pip install -q gdown
  gdown --id <FILE_ID_PACK>  -O ~/stage2_round3_pack.tar.gz
  gdown --id <FILE_ID_BANKS> -O ~/stage2_banks_v4a.tar.gz
  echo "<pack sha256 from stage2_round3_pack.tar.gz.sha256>  stage2_round3_pack.tar.gz" | (cd ~ && sha256sum -c)
  echo "$BANKS_SHA  stage2_banks_v4a.tar.gz" | (cd ~ && sha256sum -c)
  tar -xzf ~/stage2_round3_pack.tar.gz -C ~ && (cd ~/stage2_round3_pack && sha256sum -c CKPT_SHA256SUMS)
  curl -fsSL https://raw.githubusercontent.com/mrsssok2/humanoid/$HEAD/scripts/cloud_setup.sh | bash   # repo, venv, GPU check
  git -C ~/humanoid fetch -q --depth 1 origin $HEAD && git -C ~/humanoid checkout -q $HEAD
  # round 3 (p021M + gate + raw-speed penalty 2.0, 20M); tmux recommended (resumable: re-run the same line after a disconnect)
  bash ~/humanoid/scripts/cloud_run_stage2.sh --tag r3 --base-variant v4a --warm ~/stage2_round3_pack/v4a_run \\
       --init-stage2 $INIT --gate-in-env --raw-speed-penalty 2.0 --root-track --speed-cap-bounded \\
       --banks ~/stage2_banks_v4a.tar.gz --target-steps 20e6 --num-envs 4096 \\
       --price-per-h <USD/h shown by Vast> --currency USD --usd-inr <today> --spent-inr <actual Rs spent so far>
  -> cloud_preflight (driver, GPU physics) -> warm / init / bank checks -> step-0 = p021M UNDER the gate on full DEV
     (baseline B) -> 5M smoke + partial DEV -> stage2_stop1.py verdict + [y/N] (section 30 STOP 1) -> speed test -> MEASURED cost vs the cap
     -> [y/N] -> 20M fine-tune -> full DEV under the gate.
  -> download ~/runs/stage2_v4a_r3.tar.gz, sha256 it, check it opens locally, then DESTROY the instance.
EOF
tar -czf "$OUT" -C "$TMP" stage2_round3_pack
( cd "$(dirname "$OUT")" && sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256" )
cat "$OUT.sha256"
ls -la "$OUT"
