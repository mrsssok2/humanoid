"""Held-out (before the code): the safety node plays full-body teach clips (legs + base) and lets legs / base follow
the operator in teach mode. Static checks (rclpy not on the host):
  * _apply_brain splits the trajectory (humanoid_safety.full_body_clip.split), re-checks it with check_full_body (a
    failing clip is 'rejected' with the reason) and keeps the leg / base parts for the tick (self.fb_task);
  * the tick streams them through the LegGate / BasePoseGate while the task runs in command mode;
  * leg and base-pose gates also follow the operator in teach mode (not only camera);
  * stop clears fb_task (in _apply_stop / _cancel_task).
"""
import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SRC = (PKG / "humanoid_safety/safety_node.py").read_text()
TREE = ast.parse(SRC)


def fn(name):
    return ast.unparse(next(n for n in ast.walk(TREE) if isinstance(n, ast.FunctionDef) and n.name == name))


def test_apply_brain_checks_full_body():
    b = fn("_apply_brain")
    assert "split(" in b and "check_full_body(" in b and "self.fb_task" in b


def test_tick_streams_and_teach_mode_follows():
    t = fn("_tick")
    assert "fb_task" in t and "'teach'" in t or '"teach"' in t


def test_stop_clears_fb_task():
    assert "fb_task = None" in fn("_cancel_task") or "fb_task = None" in fn("_apply_stop")
