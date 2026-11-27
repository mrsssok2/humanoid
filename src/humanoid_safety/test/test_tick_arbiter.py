"""Held-out tests (committed before the fix): "stop" always wins over anything else in the same tick.

Bug being judged: the safety node handled callbacks in arrival order, so a /humanoid/mode message (e.g.
"camera") arriving right after a /humanoid/stop in the same executor cycle cleared the stop, and a brain
trajectory received just before the stop was already sent to the controller.

Spec: humanoid_safety.arbiter.TickInbox - the node's callbacks only push; the tick drains and resolves.
  push_stop(), push_mode(mode), push_brain(item), push_target(item)
  drain() -> TickDecision(stop: bool, mode: str | None, brain: list, rejected: list[(item, reason)], target)
  * any stop in the tick -> stop=True, mode=None (mode changes in that tick are ignored), every brain item
    rejected with reason "stopped", target None. Order inside the tick does not matter.
  * no stop -> mode = last mode pushed (None if none); brain items in arrival order; target = latest.
  * drain() empties the inbox: the next tick starts clean (a later mode message can unblock).
"""
from __future__ import annotations

import itertools

import pytest

EVENTS = [("stop", None), ("mode", "camera"), ("brain", "traj-1"), ("target", "pose-1"), ("mode", "command"),
          ("brain", "traj-2")]


def push(inbox, kind, payload):
    {"stop": lambda: inbox.push_stop(), "mode": lambda: inbox.push_mode(payload),
     "brain": lambda: inbox.push_brain(payload), "target": lambda: inbox.push_target(payload)}[kind]()


@pytest.mark.parametrize("order", list(itertools.permutations(range(len(EVENTS)), len(EVENTS)))[::17])
def test_stop_wins_in_any_order(order):
    from humanoid_safety.arbiter import TickInbox
    ib = TickInbox()
    for i in order:
        push(ib, *EVENTS[i])
    d = ib.drain()
    assert d.stop is True and d.mode is None and d.brain == [] and d.target is None
    assert sorted(x for x, _ in d.rejected) == ["traj-1", "traj-2"]
    assert all(r == "stopped" for _, r in d.rejected)


def test_stop_only_tick():
    from humanoid_safety.arbiter import TickInbox
    ib = TickInbox()
    ib.push_stop()
    ib.push_stop()
    d = ib.drain()
    assert d.stop and d.rejected == [] and d.brain == []


def test_no_stop_last_mode_wins_and_order_kept():
    from humanoid_safety.arbiter import TickInbox
    ib = TickInbox()
    for k, p in [("mode", "camera"), ("brain", "a"), ("target", "p1"), ("mode", "command"), ("brain", "b"),
                 ("target", "p2")]:
        push(ib, k, p)
    d = ib.drain()
    assert not d.stop and d.mode == "command" and d.brain == ["a", "b"] and d.target == "p2" and d.rejected == []


def test_drain_empties_and_next_tick_can_unblock():
    from humanoid_safety.arbiter import TickInbox
    ib = TickInbox()
    ib.push_stop()
    ib.push_mode("camera")
    assert ib.drain().stop
    empty = ib.drain()
    assert not empty.stop and empty.mode is None and empty.brain == [] and empty.target is None
    ib.push_mode("camera")
    d = ib.drain()
    assert not d.stop and d.mode == "camera"


def test_safety_node_callbacks_only_push():
    """Static check (rclpy is not on the host): mode/brain/target callbacks must not act directly."""
    import ast
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "humanoid_safety/safety_node.py").read_text()
    tree = ast.parse(src)
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for cb in ("_on_mode", "_on_brain", "_on_target"):
        called = {c.func.attr for c in ast.walk(fns[cb]) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)}
        assert called & {"push_mode", "push_brain", "push_target"}, cb
        assert not called & {"_send", "_hold", "prepare", "_cancel_task"}, (cb, called)
    tick = {c.func.attr for c in ast.walk(fns["_tick"]) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)}
    assert "drain" in tick
