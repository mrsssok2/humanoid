#!/usr/bin/env bash
# Fetch public mocap for RL phase 2 into data/mocap/ (git-ignored; NEVER commit it). Licences: docs/rl_phase2_plan.md.
#   scripts/fetch_mocap.sh cmu SUBJECT [SUBJECT ...]   # CMU BVH (cgspeed conversion, GitHub mirror una-dinosauria/cmu-mocap)
#   scripts/fetch_mocap.sh lafan1 --accept-cc-by-nc-nd # Ubisoft LAFAN1 (CC BY-NC-ND 4.0: non-commercial, no sharing of
#                                                      # adapted material) - local research use only
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=data/mocap
mkdir -p "$OUT"
case "${1:-}" in
  cmu)
    shift
    [ $# -gt 0 ] || { echo "give subject numbers, e.g. 08 35"; exit 2; }
    mkdir -p "$OUT/cmu"
    curl -fsSL -o "$OUT/cmu/READMEFIRST.txt" https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/READMEFIRST.txt
    curl -fsSL -o "$OUT/cmu/index.txt" https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/cmu-mocap-index-text.txt
    for s in "$@"; do
      d=$(printf "%03d" "$((10#$s))")
      for f in $(curl -fsSL "https://api.github.com/repos/una-dinosauria/cmu-mocap/contents/data/$d" | python3 -I -c \
                 "import sys, json; print(' '.join(x['name'] for x in json.load(sys.stdin) if x['name'].endswith('.bvh')))"); do
        [ -s "$OUT/cmu/$f" ] || curl -fsSL -o "$OUT/cmu/$f" "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/$d/$f"
      done
      echo "cmu subject $d: $(ls "$OUT"/cmu/"$((10#$s))"_*.bvh "$OUT"/cmu/"$d"_*.bvh 2>/dev/null | wc -l) files"
    done
    echo "Acknowledgement (requested by CMU): The data used in this project was obtained from mocap.cs.cmu.edu."
    echo "The database was created with funding from NSF EIA-0196217." ;;
  lafan1)
    [ "${2:-}" = "--accept-cc-by-nc-nd" ] || { echo "LAFAN1 is CC BY-NC-ND 4.0 (non-commercial, no sharing of adapted material)."
      echo "Re-run with --accept-cc-by-nc-nd to fetch it for local, non-commercial research use."; exit 2; }
    command -v git-lfs >/dev/null || { echo "needs git-lfs (the data is lafan1/lafan1.zip, 137 MB, in LFS)"; exit 1; }
    [ -d "$OUT/lafan1_repo" ] || git clone --depth 1 https://github.com/ubisoft/ubisoft-laforge-animation-dataset "$OUT/lafan1_repo"
    (cd "$OUT/lafan1_repo" && git lfs pull --include "lafan1/lafan1.zip")
    mkdir -p "$OUT/lafan1" && python3 -I -m zipfile -e "$OUT/lafan1_repo/lafan1/lafan1.zip" "$OUT/lafan1"
    cp "$OUT/lafan1_repo/license.txt" "$OUT/lafan1/LICENSE.txt"
    echo "LAFAN1: $(find "$OUT/lafan1" -name '*.bvh' | wc -l) BVH files. Cite Harvey et al., Robust Motion In-Betweening, SIGGRAPH 2020." ;;
  *) echo "usage: $0 cmu SUBJECT... | lafan1 --accept-cc-by-nc-nd"; exit 2 ;;
esac
