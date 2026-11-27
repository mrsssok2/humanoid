"""Held-out (committed before the fix): MotionLibrary works from a thread other than the one that opened it.

Day-1 03_mock_hw (2026-11-27): brain_node opens the library in __init__ (main thread) and runs agent turns on
its worker thread -> every clip failed with "SQLite objects created in a thread can only be used in that same
thread". Access must also stay serialised (several threads at once must not corrupt or raise).
"""
import threading

import numpy as np

from humanoid_brain.motion import Clip, MotionLibrary


def clip(k):
    return Clip(["a", "b"], np.linspace(0, 1, 5), np.full((5, 2), float(k)))


def test_use_from_another_thread(tmp_path):
    lib = MotionLibrary(tmp_path / "t.db")
    lib.save("main", clip(1))
    errors, got = [], {}

    def work():
        try:
            got["exists"] = lib.exists("main")
            got["clip"] = lib.load("main")
            lib.save("from thread", clip(2))
            got["names"] = [i.name for i in lib.list()]
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))
    t = threading.Thread(target=work)
    t.start()
    t.join(10)
    assert not errors, errors
    assert got["exists"] and np.array_equal(got["clip"].positions, clip(1).positions)
    assert sorted(got["names"]) == ["from thread", "main"]
    lib.close()


def test_concurrent_saves_are_serialised(tmp_path):
    lib = MotionLibrary(tmp_path / "c.db")
    errors = []

    def work(k):
        try:
            for j in range(20):
                lib.save(f"c{k} {j}", clip(k))
                lib.load(f"c{k} {j}")
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))
    ts = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert not errors, errors[:3]
    assert len(lib.list()) == 80
    lib.close()
