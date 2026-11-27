"""Mode manager core: which motion source may drive the robot (pure Python).

idle (nothing) | camera (teleop stream) | teach (teleop stream + recording) | command (brain trajectories).
Modes need their feature flag; idle is always allowed. Switching away while motion runs stops it first.
"""
from __future__ import annotations

from dataclasses import dataclass, field

MODES = ("idle", "camera", "teach", "command")
SOURCE = {"idle": None, "camera": "teleop", "teach": "teleop", "command": "brain"}
FLAG = {"camera": "camera_mode", "teach": "teach_mode", "command": "command_mode"}


@dataclass
class Decision:
    ok: bool
    reason: str = ""
    actions: list = field(default_factory=list)


class ModeManager:
    def __init__(self, flags: dict | None = None, initial: str = "idle"):
        self.flags = {k: bool(v) for k, v in (flags or {}).items()}
        self.mode = initial

    def accepts(self, source: str) -> bool:
        return SOURCE[self.mode] is not None and SOURCE[self.mode] == source

    def request(self, mode: str, motion_running: bool = False) -> Decision:
        if mode not in MODES:
            return Decision(False, f"unknown mode {mode!r}")
        if mode != "idle" and not self.flags.get(FLAG[mode], False):
            return Decision(False, f"{FLAG[mode]} flag is off")
        if mode == self.mode:
            return Decision(True)
        actions = (["stop_motion"] if motion_running else []) + [f"mode:{mode}"]
        self.mode = mode
        return Decision(True, actions=actions)
