#!/usr/bin/env bash
# Fetch Unitree G1 meshes (BSD-3) at a pinned commit into src/humanoid_description/meshes.
# Sparse + blobless clone: ~160 MB instead of the full 1.5 GB repo. CPU/network only.
set -euo pipefail
COMMIT=24d6307f85986fd489807fb54e0995a798c36b37
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TP="$ROOT/third_party/unitree_ros"
DEST="$ROOT/src/humanoid_description/meshes"
if [ ! -d "$TP/.git" ]; then
  git clone --filter=blob:none --sparse --no-checkout https://github.com/unitreerobotics/unitree_ros.git "$TP"
fi
git -C "$TP" sparse-checkout set robots/g1_description
git -C "$TP" fetch --depth 1 origin "$COMMIT" 2>/dev/null || true
git -C "$TP" checkout -q "$COMMIT"
mkdir -p "$DEST"
cp -u "$TP"/robots/g1_description/meshes/*.STL "$DEST"/
cp "$TP"/LICENSE "$DEST"/LICENSE.unitree
echo "meshes: $(ls "$DEST"/*.STL | wc -l) files, $(du -sh "$DEST" | cut -f1) -> $DEST"
