"""Held-out tests for motion clips, voice-edit ops and the teach-mode library (written before the code).

Spec:
  * Clip: joint_names, times (s, start 0, strictly increasing), positions (N, J) float64, meta dict.
  * Ops are pure math (no joint-limit clipping; the safety filter clamps later). Each op is
    serialisable ({"op": name, ...}) so LLM plans and the library can store edit histories.
  * Exact reversibility: invertible ops have inverse() with apply(inverse(apply(c))) == c (to float
    rounding); every op is undoable exactly through EditStack (recomputed from the base clip).
  * Mirror: swap left_/right_ joints; negate roll and yaw joints (rotations about x and z are reflected
    by the sagittal plane), keep pitch / elbow / knee. Verified here against URDF FK.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from humanoid_brain.motion import (Amplitude, Clip, ClipExists, ClipNotFound, ClipRecorder, EditStack, InvalidName,
                                   Loop, Mask, Mirror, MotionLibrary, Reverse, Speed, Trim, blend, op_from_dict,
                                   sequence)

REPO = Path(__file__).resolve().parents[3]
G1PL = REPO / "src/humanoid_description/urdf/upstream/g1_pl.urdf"
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
JOINTS = ([f"left_{j}_joint" for j in ARM] + [f"right_{j}_joint" for j in ARM]
          + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "neck_pitch_joint", "neck_yaw_joint"])


def wave_clip(n=61, dur=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, dur, n)
    q = 0.3 * np.sin(2 * np.pi * np.outer(t, rng.uniform(0.3, 1.2, len(JOINTS))) + rng.uniform(0, 6, len(JOINTS)))
    q += rng.normal(scale=0.2, size=len(JOINTS))
    return Clip(JOINTS, t, q, meta={"name": "wave"})


def col(c, name):
    return c.positions[:, c.joint_names.index(name)]


# ---------------------------------------------------------------- clip basics
def test_clip_validation():
    with pytest.raises(ValueError):
        Clip(["a"], [0.0, 0.0], [[0.0], [1.0]])          # not strictly increasing
    with pytest.raises(ValueError):
        Clip(["a", "b"], [0.0, 1.0], [[0.0], [1.0]])     # shape mismatch
    with pytest.raises(ValueError):
        Clip(["a"], [0.0, 1.0], [[0.0], [np.nan]])       # non-finite
    with pytest.raises(ValueError):
        Clip(["a", "a"], [0.0, 1.0], [[0, 0], [1, 1]])   # duplicate joint names
    c = Clip(["a"], [5.0, 6.0], [[0.0], [1.0]])
    assert c.times[0] == 0.0 and c.duration == 1.0       # re-based to start at 0


def test_sample_interpolates_and_clamps():
    c = Clip(["a"], [0.0, 1.0], [[0.0], [2.0]])
    assert c.sample(0.25)[0] == pytest.approx(0.5)
    assert c.sample(-1)[0] == 0.0 and c.sample(9)[0] == 2.0


# ---------------------------------------------------------------- ops: exact inverses
@pytest.mark.parametrize("op", [Speed(1.7), Speed(0.4), Amplitude(1.5), Amplitude(0.5, about="mean"), Mirror(), Reverse()])
def test_inverse_restores_clip(op):
    c = wave_clip()
    back = op.inverse().apply(op.apply(c))
    assert back.joint_names == c.joint_names
    np.testing.assert_allclose(back.times, c.times, rtol=0, atol=1e-12)
    np.testing.assert_allclose(back.positions, c.positions, rtol=0, atol=1e-12)


def test_speed_changes_duration_not_shape():
    c = wave_clip()
    f = Speed(2.0).apply(c)
    assert f.duration == pytest.approx(c.duration / 2)
    np.testing.assert_array_equal(f.positions, c.positions)


def test_amplitude_scales_about_first_frame():
    c = wave_clip()
    a = Amplitude(2.0).apply(c)
    np.testing.assert_allclose(a.positions - c.positions[0], 2.0 * (c.positions - c.positions[0]), atol=1e-12)


@pytest.mark.parametrize("bad", [lambda: Speed(0), lambda: Speed(-1), lambda: Amplitude(0), lambda: Loop(0),
                                 lambda: Speed(float("nan"))])
def test_bad_parameters_rejected(bad):
    with pytest.raises(ValueError):
        bad()


def test_mirror_is_self_inverse_and_swaps_sides():
    c = wave_clip()
    m = Mirror().apply(c)
    np.testing.assert_array_equal(Mirror().apply(m).positions, c.positions)
    np.testing.assert_allclose(col(m, "right_elbow_joint"), col(c, "left_elbow_joint"))
    np.testing.assert_allclose(col(m, "right_shoulder_roll_joint"), -col(c, "left_shoulder_roll_joint"))
    np.testing.assert_allclose(col(m, "waist_yaw_joint"), -col(c, "waist_yaw_joint"))
    np.testing.assert_allclose(col(m, "waist_pitch_joint"), col(c, "waist_pitch_joint"))
    np.testing.assert_allclose(col(m, "neck_yaw_joint"), -col(c, "neck_yaw_joint"))


def test_mirror_matches_urdf_geometry():
    """Mirrored right arm must be the sagittal reflection of the original left arm (URDF FK)."""
    from humanoid_teleop.retarget.kinematics import URDFModel
    model = URDFModel(G1PL)
    c = wave_clip(n=5)
    m = Mirror().apply(c)
    flip = np.diag([1.0, -1.0, 1.0])
    for k in range(c.n_frames):
        src = dict(zip(c.joint_names, c.positions[k]))
        dst = dict(zip(m.joint_names, m.positions[k]))
        L = model.chain("torso_link", "left_wrist_yaw_link")
        R = model.chain("torso_link", "right_wrist_yaw_link")
        TL = L.fk([src[n] for n in L.joint_names]).tip
        TR = R.fk([dst[n] for n in R.joint_names]).tip
        np.testing.assert_allclose(TR[:3, 3], flip @ TL[:3, 3], atol=2e-3)       # wrist position
        np.testing.assert_allclose(TR[:3, 0], flip @ TL[:3, 0], atol=2e-3)       # hand direction


def test_mask_only_left_arm():
    c = wave_clip()
    m = Mask(keep=["left_arm"]).apply(c)
    for n in JOINTS:
        if n.startswith("left_"):
            np.testing.assert_array_equal(col(m, n), col(c, n))
        else:
            assert np.all(col(m, n) == col(c, n)[0])     # held at the clip's first frame
    assert Mask(keep=["left_arm"]).inverse() is None     # not invertible -> undo via EditStack


def test_mask_unknown_group_rejected():
    with pytest.raises(ValueError):
        Mask(keep=["left_tentacle"])


def test_loop_and_trim():
    c = wave_clip()
    lp = Loop(3).apply(c)
    assert lp.n_frames == 3 * c.n_frames
    assert np.all(np.diff(lp.times) > 0)
    np.testing.assert_array_equal(lp.positions[c.n_frames:2 * c.n_frames], c.positions)
    first = Trim(0.0, c.duration).apply(lp)
    np.testing.assert_allclose(first.positions, c.positions, atol=1e-12)


def test_blend_and_sequence():
    a, b = wave_clip(seed=1), wave_clip(seed=2)
    np.testing.assert_allclose(blend(a, b, 0.0).positions, a.positions, atol=1e-12)
    np.testing.assert_allclose(blend(a, b, 1.0).positions, b.positions, atol=1e-12)
    h = blend(a, b, 0.5)
    np.testing.assert_allclose(h.positions, 0.5 * (a.positions + b.positions), atol=1e-12)
    s = sequence([a, b], transition=0.5)
    assert s.duration == pytest.approx(a.duration + 0.5 + b.duration)
    assert np.all(np.diff(s.times) > 0)
    # transition = minimum-jerk from a's last pose to b's first: peak speed 1.875 * |delta| / T, so no
    # sample step anywhere may exceed max(own steps, that bound * dt)
    dt = a.duration / (a.n_frames - 1)
    bound = 1.875 * np.abs(b.positions[0] - a.positions[-1]).max() / 0.5 * dt
    own = max(np.abs(np.diff(a.positions, axis=0)).max(), np.abs(np.diff(b.positions, axis=0)).max())
    assert np.abs(np.diff(s.positions, axis=0)).max() <= max(own, bound) * 1.05 + 1e-9
    np.testing.assert_allclose(s.sample(a.duration + 0.5), b.positions[0], atol=1e-9)
    with pytest.raises(ValueError):
        blend(a, Clip(["x"], [0, 1], [[0], [1]]), 0.5)


def test_ops_serialise_roundtrip():
    c = wave_clip()
    for op in [Speed(1.3), Amplitude(0.8, about="mean"), Mirror(), Mask(keep=["right_arm", "head"]), Loop(2),
               Reverse(), Trim(0.2, 1.1)]:
        d = op.to_dict()
        assert isinstance(d["op"], str)
        op2 = op_from_dict(d)
        np.testing.assert_array_equal(op2.apply(c).positions, op.apply(c).positions)
    with pytest.raises(ValueError):
        op_from_dict({"op": "teleport"})


def test_edit_stack_exact_undo_redo():
    c = wave_clip()
    es = EditStack(c)
    es.push(Speed(2.0))
    es.push(Mask(keep=["left_arm"]))
    es.push(Amplitude(1.4))
    after = es.current
    es.undo()
    es.undo()
    np.testing.assert_array_equal(es.current.positions, Speed(2.0).apply(c).positions)
    es.redo()
    es.redo()
    np.testing.assert_array_equal(es.current.positions, after.positions)
    es.undo(), es.undo(), es.undo()
    np.testing.assert_array_equal(es.current.positions, c.positions)
    np.testing.assert_array_equal(es.current.times, c.times)
    with pytest.raises(IndexError):
        es.undo()


# ---------------------------------------------------------------- recorder
def test_recorder_builds_clip():
    rec = ClipRecorder(["a", "b"])
    for k in range(10):
        rec.add(100.0 + k / 30, {"a": k * 0.1, "b": -k * 0.1})
    rec.add(100.0 + 9 / 30, {"a": 5.0, "b": 5.0})       # duplicate timestamp ignored
    c = rec.to_clip()
    assert c.n_frames == 10 and c.times[0] == 0.0
    with pytest.raises(ValueError):
        ClipRecorder(["a"]).to_clip()                    # too short


# ---------------------------------------------------------------- teach-mode library (SQLite)
def test_library_save_load_list_delete(tmp_path):
    lib = MotionLibrary(tmp_path / "moves.db")
    c = wave_clip()
    lib.save("Salute", c)
    got = lib.load("  salute ")                           # names are case/space-insensitive
    np.testing.assert_array_equal(got.positions, c.positions)   # bit-exact
    np.testing.assert_array_equal(got.times, c.times)
    assert got.joint_names == c.joint_names
    with pytest.raises(ClipExists):
        lib.save("SALUTE", c)
    lib.save("salute", Speed(2).apply(c), overwrite=True)
    assert lib.load("salute").duration == pytest.approx(c.duration / 2)
    lib.save("big wave", c, source="teach", ops=[Amplitude(1.5).to_dict()])
    names = [i.name for i in lib.list()]
    assert set(names) == {"salute", "big wave"}
    info = {i.name: i for i in lib.list()}["big wave"]
    assert info.n_frames == c.n_frames and info.duration == pytest.approx(c.duration) and info.ops[0]["op"] == "amplitude"
    lib.rename("big wave", "huge wave")
    assert lib.delete("huge wave") is True and lib.delete("huge wave") is False
    with pytest.raises(ClipNotFound):
        lib.load("huge wave")
    lib.close()
    # persists across connections
    lib2 = MotionLibrary(tmp_path / "moves.db")
    assert [i.name for i in lib2.list()] == ["salute"]


@pytest.mark.parametrize("name", ["", "   ", "x" * 65, "drop table; --", "wave\n", "../etc"])
def test_library_rejects_bad_names(tmp_path, name):
    lib = MotionLibrary(tmp_path / "m.db")
    with pytest.raises(InvalidName):
        lib.save(name, wave_clip())


def test_library_blob_is_not_pickle(tmp_path):
    """Stored data must load with allow_pickle=False (a shared .db must never execute code)."""
    lib = MotionLibrary(tmp_path / "m.db")
    lib.save("wave", wave_clip())
    lib.close()
    con = sqlite3.connect(tmp_path / "m.db")
    blob = con.execute("SELECT data FROM clips").fetchone()[0]
    import io
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        assert set(z.files) >= {"times", "positions"}
