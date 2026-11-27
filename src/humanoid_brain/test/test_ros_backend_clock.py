"""Held-out (committed before the fix): the brain's confirmation deadline follows the robot's clock.

Day-1 05 re-run (2026-11-27 19:00 IST): 'dance' failed with "no confirmation from the safety node" although it
was tracking (0.06 deg): RosRobot's deadline was wall clock (time.monotonic) + the trajectory duration, which is
in sim seconds; at RTF 0.6 the ~10 s dance takes ~17 s of wall time > 10 + 3 s.
Spec: RosRobot(..., clock=wall, motion_clock=sim, wall_backstop_factor=4.0)
  * motion deadline: (duration + confirm_timeout_s) on motion_clock (defaults to clock: behaviour unchanged);
  * backstop: never wait longer than wall_backstop_factor x that limit on the wall clock (a frozen sim still
    fails closed, with "no confirmation from the safety node").
Fake clocks: wall = 20 x real elapsed time, so a 10 s clip takes ~0.5-2.6 s of real time.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from humanoid_brain.agent.ros_backend import RosRobot
from humanoid_brain.motion import Clip

SPEED = 20.0          # run_until_idle polls every 0.1 real s = 2 fake s: the timing resolution here


class Clocks:
    def __init__(self, rtf):
        self.t0, self.rtf, self.frozen = time.monotonic(), rtf, False

    def wall(self):
        return (time.monotonic() - self.t0) * SPEED

    def sim(self):
        return 0.0 if self.frozen else self.wall() * self.rtf


def traj(duration):
    return Clip(["a"], np.linspace(0, duration, 11), np.zeros((11, 1)))


def run(robot, duration, done_at_wall=None, clocks=None):
    tid = robot.execute(traj(duration), None, "dance", "dance")
    if done_at_wall is not None:
        def deliver():
            while clocks.wall() < done_at_wall:
                time.sleep(0.002)
            robot.on_event({"id": tid, "status": "done"})
        threading.Thread(target=deliver, daemon=True).start()
    t = time.monotonic()
    robot.run_until_idle()
    return robot.executed[-1], (time.monotonic() - t) * SPEED


def test_slow_sim_still_confirms():
    """RTF 0.6: a 10 s clip is confirmed at wall 17 s; the old wall deadline (13 s) would fail it."""
    c = Clocks(rtf=0.6)
    r = RosRobot(lambda *a: None, lambda: None, lambda m: None, confirm_timeout_s=3.0, clock=c.wall, motion_clock=c.sim)
    task, _ = run(r, 10.0, done_at_wall=17.0, clocks=c)
    assert task["status"] == "done", task["reason"]


def test_no_event_fails_on_the_motion_clock():
    c = Clocks(rtf=0.6)
    r = RosRobot(lambda *a: None, lambda: None, lambda m: None, confirm_timeout_s=3.0, clock=c.wall, motion_clock=c.sim)
    task, waited = run(r, 10.0)
    assert task["status"] == "failed" and task["reason"] == "no confirmation from the safety node"
    assert 13.0 / 0.6 - 1 <= waited <= 13.0 / 0.6 + 4, waited          # ~21.7 wall s: sim reached 13 s


def test_frozen_sim_fails_closed_on_the_wall_backstop():
    c = Clocks(rtf=1.0)
    c.frozen = True
    r = RosRobot(lambda *a: None, lambda: None, lambda m: None, confirm_timeout_s=3.0, clock=c.wall, motion_clock=c.sim,
                 wall_backstop_factor=4.0)
    task, waited = run(r, 10.0)
    assert task["status"] == "failed" and task["reason"] == "no confirmation from the safety node"
    assert 52.0 - 1 <= waited <= 52.0 + 4, waited                       # 4 x (10 + 3) wall seconds


def test_default_is_unchanged_single_clock():
    c = Clocks(rtf=1.0)
    r = RosRobot(lambda *a: None, lambda: None, lambda m: None, confirm_timeout_s=3.0, clock=c.wall)
    task, waited = run(r, 10.0)
    assert task["status"] == "failed" and 13.0 - 1 <= waited <= 13.0 + 4, waited


def test_brain_node_passes_its_ros_clock():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "humanoid_brain/brain_node.py").read_text()
    assert "motion_clock=" in src and "get_clock()" in src
