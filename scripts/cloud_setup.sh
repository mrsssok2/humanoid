#!/usr/bin/env bash
# One-time setup of a rented GPU box (Thunder Compute A100, Vast.ai RTX 4090, ...: plain Ubuntu + NVIDIA driver/CUDA)
# for RL phase 2 stage 1. No secrets: the repo is public; nothing here logs in anywhere.
#   bash cloud_setup.sh            (or: curl -fsSL https://raw.githubusercontent.com/mrsssok2/humanoid/master/scripts/cloud_setup.sh | bash)
# Result: ~/humanoid (repo), ~/humanoid-venv (Python >= 3.12 + the SAME pinned set as Colab cell 4: requirements-train.txt
# = jax / jaxlib / jax-cuda12-plugin[with-cuda] / jax-cuda12-pjrt 0.12.1, playground 0.2.0, brax 0.14.2, mujoco 4.0.1, ...),
# MuJoCo Menagerie fetched, and a LOUD failure if JAX does not see the GPU.
set -euo pipefail
REPO_URL=${REPO_URL:-https://github.com/mrsssok2/humanoid.git}
BRANCH=${BRANCH:-master}
WORK=${WORK:-$HOME/humanoid}
VENV=${VENV:-$HOME/humanoid-venv}
die() { echo; echo ">>> SETUP FAILED: $* <<<"; exit 1; }

command -v nvidia-smi >/dev/null || die "nvidia-smi not found: this box has no NVIDIA driver"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || die "nvidia-smi failed"
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
if ! command -v git >/dev/null; then $SUDO apt-get update -qq && $SUDO apt-get install -y -qq git; fi

[ -d "$WORK/.git" ] || git clone --depth 1 -b "$BRANCH" "$REPO_URL" "$WORK"
git -C "$WORK" pull --ff-only || true

# Python >= 3.12 (jax 0.12.1 requires it; Ubuntu 22.04 ships 3.10 -> uv provides 3.12)
PY=python3
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  [ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
  PIP=(uv pip install --python "$VENV/bin/python")
else
  if ! python3 -m venv --help >/dev/null 2>&1; then $SUDO apt-get install -y -qq python3-venv; fi
  [ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
  PIP=("$VENV/bin/python" -m pip install)
  "$VENV/bin/python" -m pip install -q --upgrade pip
fi
echo "python: $("$VENV/bin/python" --version)"

# one clean, matching JAX set (a fresh venv has no other jax / plugin to clash with)
"${PIP[@]}" -q -r "$WORK/requirements-train.txt" || die "pip install of requirements-train.txt failed"
"$VENV/bin/python" - <<'PY' || exit 1
import importlib.metadata as md, sys
want = {"jax": "0.12.1", "jaxlib": "0.12.1", "jax-cuda12-plugin": "0.12.1", "jax-cuda12-pjrt": "0.12.1"}
have = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in md.distributions()
        if d.metadata["Name"].lower().replace("_", "-").startswith(("jax-cuda", "jax-rocm")) or
        d.metadata["Name"].lower().replace("_", "-") in ("jax", "jaxlib")}
if have != want:
    sys.exit(f"\n>>> SETUP FAILED: jax set {have} != {want} <<<")
import jax
devs = jax.devices()
print("jax", jax.__version__, devs)
if not any(d.platform == "gpu" for d in devs):
    sys.exit(f"\n>>> SETUP FAILED: NO GPU in jax.devices() = {devs} (driver / CUDA 12 mismatch?) <<<")
PY
"$VENV/bin/python" -c "from mujoco_playground._src import mjx_env; mjx_env.ensure_menagerie_exists(); print('menagerie ok')" \
  || die "MuJoCo Menagerie download failed"
"$VENV/bin/python" -m pip freeze > "$WORK/pip_freeze_cloud.txt" 2>/dev/null || uv pip freeze --python "$VENV/bin/python" > "$WORK/pip_freeze_cloud.txt"
echo
echo ">>> SETUP OK. Next: bash $WORK/scripts/cloud_run_stage1.sh --price-per-h PRICE [--currency USD] --init-from ~/v2_ckpt/000121405440 <<<"
