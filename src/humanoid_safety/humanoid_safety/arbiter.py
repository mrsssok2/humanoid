"""Per-tick input arbitration for the safety node (pure Python): `stop` always wins within a tick.

ROS callbacks only push; the node's tick drains once and acts on the result. Within one tick:
  * any stop -> stop; mode changes in that tick are ignored, brain trajectories are rejected ("stopped"),
    the camera target is discarded. Arrival order inside the tick does not matter.
  * otherwise -> the last mode pushed, brain trajectories in arrival order, the latest target.
The next tick starts empty, so only a mode message arriving *after* the stop's tick can unblock motion.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TickDecision:
    stop: bool = False
    mode: str | None = None
    brain: list = field(default_factory=list)
    rejected: list = field(default_factory=list)      # [(item, reason)]
    target: object = None


class TickInbox:
    def __init__(self):
        self._stop, self._mode, self._brain, self._target = False, None, [], None

    def push_stop(self):
        self._stop = True

    def push_mode(self, mode: str):
        self._mode = mode

    def push_brain(self, item):
        self._brain.append(item)

    def push_target(self, item):
        self._target = item

    def drain(self) -> TickDecision:
        if self._stop:
            d = TickDecision(stop=True, rejected=[(b, "stopped") for b in self._brain])
        else:
            d = TickDecision(mode=self._mode, brain=list(self._brain), target=self._target)
        self.__init__()
        return d
