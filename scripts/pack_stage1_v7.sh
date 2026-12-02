#!/usr/bin/env bash
# Upload pack for the stage-1 v7 legs retrain (plan section 27). Run locally; uploads NOTHING.
#   scripts/pack_stage1_v7.sh   ->  rl_runs/upload/stage1_v7_pack.tar.gz + .sha256 (git-ignored: contains weights)
# Contents: v4a_ckpt/000006389760/ (the checkpoint stage 1 was judged on = the warm start of every v7 pilot) and
# PACK.txt (repo commit the box must run, the box commands, the checkpoint's own file hashes).
# Refuses when the working tree is dirty or HEAD is not on origin/master (the box clones origin; it must run this code).
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=rl_runs/review/sweep_v4a_v4b_v4c_20261201T071853/sweep_v4a_v4b_v4c/full_v4a
CK=000006389760
OUT=rl_runs/upload/stage1_v7_pack.tar.gz
[ -d "$SRC/s000/$CK" ] || { echo "missing warm start $SRC/s000/$CK"; exit 1; }
grep -q "\"exported_from\": \"[^\"]*/$CK\"" "$SRC/DONE" || { echo "$SRC/DONE was not exported from $CK"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "working tree dirty: commit first"; exit 1; }
git fetch -q origin
HEAD=$(git rev-parse HEAD)
git merge-base --is-ancestor "$HEAD" origin/master || { echo "HEAD $HEAD is not on origin/master: push first"; exit 1; }
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stage1_v7_pack/v4a_ckpt"
cp -a "$SRC/s000/$CK" "$TMP/stage1_v7_pack/v4a_ckpt/"
cp "$SRC/DONE" "$TMP/stage1_v7_pack/v4a_ckpt/DONE_full_v4a.json"
( cd "$TMP/stage1_v7_pack" && find v4a_ckpt -type f | sort | xargs sha256sum > CKPT_SHA256SUMS )
cat > "$TMP/stage1_v7_pack/PACK.txt" <<EOF
stage-1 v7 legs retrain pack, built $(date -u +%FT%TZ)
repo commit (the box must run exactly this): $HEAD
warm start: full_v4a checkpoint $CK (the stage-1 policy stage 2 / p021M was warm-started from)
plan: docs/rl_phase2_plan.md section 27 (decision rule pre-registered there)

On the Vast box (RTX 4090), after unpacking this tar in \$HOME:
  curl -fsSL https://raw.githubusercontent.com/mrsssok2/humanoid/$HEAD/scripts/cloud_setup.sh | bash   # repo, venv, GPU check
  git -C ~/humanoid fetch -q --depth 1 origin $HEAD && git -C ~/humanoid checkout -q $HEAD   # shallow clone: fetch the pinned commit
  (cd ~/stage1_v7_pack && sha256sum -c CKPT_SHA256SUMS)
  bash ~/humanoid/scripts/cloud_run_stage1.sh --variants v7a,v7b,v7c --init-from ~/stage1_v7_pack/v4a_ckpt/$CK \\
       --pilot-steps 20e6 --target-steps 60e6 --num-envs 2048 --price-per-h <USD/h shown by Vast> --currency USD \\
       --usd-inr <today> --spent-inr <actual Rs spent so far>
  -> pre-flight (checkpoint loads into v7a/b/c), ~2 min speed test, MEASURED projection vs the cap, then [y/N].
  -> download ~/runs/sweep_v7a_v7b_v7c.tar.gz, check it opens locally, then DESTROY the instance.
DEV only; no held-out on the box.
EOF
tar -czf "$OUT" -C "$TMP" stage1_v7_pack
( cd "$(dirname "$OUT")" && sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256" )
cat "$OUT.sha256"
ls -la "$OUT"
