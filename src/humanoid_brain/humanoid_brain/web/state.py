"""Dashboard state (pure Python, thread-safe): what the robot stack reports, for GET /api/state."""
from __future__ import annotations

import json
import threading
import time
from collections import Counter

NEAR_LIMIT_RAD = 0.05


class DashboardState:
    def __init__(self, limits: dict | None = None, voice: bool = False):
        self.limits = dict(limits or {})
        self.voice = bool(voice)
        self._lock = threading.Lock()
        self.mode, self.stopped = "unknown", False
        self.last_command, self.last_reply = None, None
        self.last_status, self.last_reason, self.counts = None, None, Counter()
        self.joints = {}

    def on_mode(self, mode: str):
        with self._lock:
            self.mode = mode
            if mode not in ("idle", "unknown"):
                self.stopped = False

    def on_event(self, data: str):
        try:
            d = json.loads(data)
        except (ValueError, TypeError):
            return
        st = str(d.get("status", ""))
        with self._lock:
            self.last_status, self.last_reason = st, str(d.get("reason", ""))
            self.counts[st] += 1
            if st == "stopped" or self.last_reason == "stopped":   # live: status "cancelled", reason "stopped"
                self.stopped = True
            elif st in ("accepted", "done"):
                self.stopped = False

    def on_reply(self, text: str):
        try:                                      # the brain publishes {"text", "reply", "outcome", "claims", ...}
            d = json.loads(text)
            text = str(d["reply"]) if isinstance(d, dict) and "reply" in d else text
        except (ValueError, TypeError):
            pass
        with self._lock:
            self.last_reply = text

    def on_joints(self, names, positions):
        with self._lock:
            for n, p in zip(names, positions):
                self.joints[str(n)] = float(p)

    def on_command(self, text: str, source: str):
        with self._lock:
            self.last_command = {"text": text, "source": source, "t": time.time()}

    def snapshot(self) -> dict:
        with self._lock:
            margins = {n: min(q - self.limits[n][0], self.limits[n][1] - q) for n, q in self.joints.items()
                       if n in self.limits}
            return {"mode": self.mode, "stopped": self.stopped, "last_command": self.last_command,
                    "last_reply": self.last_reply,
                    "safety": {"last_status": self.last_status, "last_reason": self.last_reason,
                               "counts": dict(self.counts)},
                    "joints": dict(self.joints),
                    "limit_margin_min_rad": min(margins.values()) if margins else None,
                    "joints_near_limit": sorted(n for n, m in margins.items() if m < NEAR_LIMIT_RAD),
                    "voice": self.voice}
