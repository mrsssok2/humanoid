"""Held-out tests: teach library (SQLite) save / load / rename / delete, and reversible edits undo exactly.

Complements test_motion_ops.py. "Exactly" means bit-for-bit (np.array_equal), not approx.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from humanoid_brain.motion import (Amplitude, Clip, ClipExists, ClipNotFound, EditStack, InvalidName, Loop, Mask,
                                   Mirror, MotionLibrary, Reverse, Speed, Trim, op_from_dict)
from humanoid_brain.safety import UPPER_BODY_JOINTS


def taught_clip(seed=0, n=90):
    """A teach-mode-like recording: all 19 upper-body joints, irregular but increasing timestamps."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(0.025, 0.04, n))
    t -= t[0]
    q = np.cumsum(rng.normal(0, 0.01, (n, len(UPPER_BODY_JOINTS))), axis=0)
    return Clip(list(UPPER_BODY_JOINTS), t, q, meta={"source": "teach"})


def same(a: Clip, b: Clip):
    return (a.joint_names == b.joint_names and np.array_equal(a.times, b.times)
            and np.array_equal(a.positions, b.positions))


@pytest.fixture
def lib(tmp_path):
    lb = MotionLibrary(tmp_path / "teach.db")
    yield lb
    lb.close()


# ---------------------------------------------------------------- save / load
def test_save_load_bit_exact(lib):
    c = taught_clip()
    assert lib.save("Victory Dance", c) == "victory dance"
    assert same(lib.load("victory dance"), c)
    assert lib.exists("VICTORY   dance")


def test_load_missing_raises(lib):
    with pytest.raises(ClipNotFound):
        lib.load("nothing here")


def test_persists_across_reopen(tmp_path):
    c = taught_clip(1)
    with MotionLibrary(tmp_path / "x.db") as a:
        a.save("salute", c)
        a.rename("salute", "big salute")
    with MotionLibrary(tmp_path / "x.db") as b:
        assert [i.name for i in b.list()] == ["big salute"]
        assert same(b.load("big salute"), c)


# ---------------------------------------------------------------- rename
def test_rename_keeps_data_and_history(lib):
    c = taught_clip(2)
    lib.save("wave2", c, ops=[{"op": "speed", "factor": 2.0}], base="wave")
    info0 = {i.name: i for i in lib.list()}["wave2"]
    assert lib.rename("wave2", "Fast Wave") == "fast wave"
    assert not lib.exists("wave2")
    assert same(lib.load("fast wave"), c)
    info = {i.name: i for i in lib.list()}["fast wave"]
    assert info.ops == info0.ops and info.base == "wave" and info.created == info0.created


def test_rename_onto_existing_refused_and_nothing_changes(lib):
    a, b = taught_clip(3), taught_clip(4)
    lib.save("a", a)
    lib.save("b", b)
    with pytest.raises(ClipExists):
        lib.rename("a", "B")
    assert same(lib.load("a"), a) and same(lib.load("b"), b)


def test_rename_missing_refused(lib):
    with pytest.raises(ClipNotFound):
        lib.rename("ghost", "spirit")


@pytest.mark.parametrize("bad", ["", "x" * 65, "../etc", "drop table; --"])
def test_rename_to_invalid_name_refused_and_original_kept(lib, bad):
    c = taught_clip(5)
    lib.save("keep me", c)
    with pytest.raises(InvalidName):
        lib.rename("keep me", bad)
    assert same(lib.load("keep me"), c)


def test_rename_case_only_is_noop(lib):
    lib.save("bow", taught_clip(6))
    assert lib.rename("bow", "BOW") == "bow"
    assert [i.name for i in lib.list()] == ["bow"]


# ---------------------------------------------------------------- delete
def test_delete_is_exact(lib):
    for k, n in enumerate(["one", "two", "three"]):
        lib.save(n, taught_clip(10 + k))
    assert lib.delete("TWO") is True
    assert [i.name for i in lib.list()] == ["one", "three"]
    assert lib.delete("two") is False
    with pytest.raises(ClipNotFound):
        lib.load("two")


def test_sql_like_names_never_touch_the_table(lib, tmp_path):
    lib.save("o brien", taught_clip(7))
    with pytest.raises(InvalidName):
        lib.save("robert'); drop table clips; --", taught_clip(8))
    con = sqlite3.connect(tmp_path / "teach.db")
    assert con.execute("SELECT count(*) FROM clips").fetchone()[0] == 1
    con.close()


# ---------------------------------------------------------------- reversible edits undo exactly
REVERSIBLE = [Speed(2.0), Speed(0.37), Amplitude(1.3), Amplitude(0.45, about="mean"), Mirror(), Reverse()]
LOSSY = [Mask(keep=["left_arm"]), Loop(3), Trim(0.2, 1.5)]


@pytest.mark.parametrize("seed", range(5))
def test_edit_stack_undo_is_bit_exact_after_random_edits(seed):
    rng = np.random.default_rng(seed)
    base = taught_clip(seed)
    es = EditStack(base)
    history = [base]
    for _ in range(6):
        ops = REVERSIBLE + LOSSY
        es.push(ops[int(rng.integers(len(ops)))])
        history.append(es.current)
    for k in range(len(history) - 1, 0, -1):
        assert same(es.current, history[k])
        es.undo()
    assert same(es.current, base)
    for k in range(1, len(history)):
        es.redo()
        assert same(es.current, history[k])


def test_new_edit_after_undo_drops_redo():
    es = EditStack(taught_clip())
    es.push(Speed(2.0))
    es.push(Mirror())
    es.undo()
    es.push(Amplitude(0.8))
    with pytest.raises(IndexError):
        es.redo()


def test_saved_edit_history_rebuilds_the_saved_clip_exactly(lib):
    """Save base + edited clip with its op list; replaying the stored ops on the stored base reproduces the
    stored edited clip bit-for-bit, and undoing every op gets the base back bit-for-bit."""
    base = taught_clip(8)
    lib.save("dance", base)
    ops = [Speed(1.5), Mirror(), Amplitude(1.2), Mask(keep=["right_arm"])]
    es = EditStack(lib.load("dance"))
    for op in ops:
        es.push(op)
    lib.save("dance v2", es.current, ops=[o.to_dict() for o in ops], base="dance")
    info = {i.name: i for i in lib.list()}["dance v2"]
    es2 = EditStack(lib.load(info.base))
    for d in info.ops:
        es2.push(op_from_dict(d))
    assert same(es2.current, lib.load("dance v2"))
    for _ in ops:
        es2.undo()
    assert same(es2.current, base)
