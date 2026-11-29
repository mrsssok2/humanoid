"""Motion-bank builder (unit tests, with the code): G1+ MJCF as the FK model (the stock G1 is used in training)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
MJCF = ROOT / "src/humanoid_description/mjcf/g1_plus.xml"
mujoco = pytest.importorskip("mujoco")
needs_meshes = pytest.mark.skipif(not any((ROOT / "src/humanoid_description/meshes").glob("*.STL")), reason="meshes")


@needs_meshes
def test_bank_from_synthetic_standing_clip():
    from humanoid_rl.mjcf import expected_limits
    from humanoid_rl.mocap.retarget_clip import bvh_to_clip, standing_test_skeleton
    from humanoid_rl.stage2.bank_build import build_bank
    names = [n for n in sorted(expected_limits()) if not n.startswith("neck")]
    clip = bvh_to_clip(standing_test_skeleton(frames=90))
    model = mujoco.MjModel.from_xml_path(str(MJCF))
    bank, rep = build_bank([("t_01", clip, "walk", 1), ("t_02", clip, "small_hops", 5)], model, names, max_s=1.2)
    assert bank.joints.shape[2] == 29 and bank.keypoints.shape[2:] == (8, 3)
    assert set(bank.level.tolist()) == {1, 5} and np.all(bank.length >= 50)
    assert np.allclose(bank.root_vel, 0, atol=1e-6) and np.allclose(bank.height, 0, atol=1e-6)
    left_ankle_z = bank.keypoints[0, 0, 6, 2]
    assert left_ankle_z < -0.5                      # ankles far below the pelvis for a standing pose


@needs_meshes
def test_real_cmu_clip_if_present():
    bvh = ROOT / "data/mocap/cmu/08_01.bvh"
    if not bvh.exists():
        pytest.skip("local CMU clip not fetched")
    from humanoid_rl.mjcf import expected_limits
    from humanoid_rl.mocap.bvh import parse
    from humanoid_rl.mocap.retarget_clip import MocapConfig, bvh_to_clip
    from humanoid_rl.stage2.bank_build import build_bank
    names = [n for n in sorted(expected_limits()) if not n.startswith("neck")]
    clip = bvh_to_clip(parse(bvh.read_text()), MocapConfig(drop_first_frame=True))
    bank, rep = build_bank([("08_01", clip, "walk", 1)], mujoco.MjModel.from_xml_path(str(MJCF)), names)
    fwd = bank.root_vel[0, :bank.length[0], 0]
    assert 0.2 < np.median(fwd) < 0.6               # slowed under the caps: ~0.49 m/s (plan section 6)
