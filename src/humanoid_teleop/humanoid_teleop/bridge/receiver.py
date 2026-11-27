"""Latest-wins stream tracking and a non-blocking UDP receiver (no ROS).

Live teleoperation wants the *newest* pose, never a backlog: frames older than the newest accepted one
are discarded and counted. Counters:
  received   decoded frames (including late / duplicate ones)
  accepted   frames that became the newest (these are published)
  late       arrived after a newer frame (out of order) -> discarded
  duplicates seq already seen -> discarded
  dropped    seqs between the first and the newest that never arrived (a late arrival un-counts itself)
  malformed  datagrams that failed to decode
  sessions   distinct sender sessions (a new session id resets sequence tracking)
"""
from __future__ import annotations

import socket
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import protocol as P

_MOD = 2**32
_WINDOW = 4096  # remembered seqs for duplicate / late detection


def seq_newer(a: int, b: int) -> bool:
    """True if a is newer than b in uint32 serial-number arithmetic (RFC 1982)."""
    d = (a - b) % _MOD
    return 0 < d < _MOD // 2


@dataclass
class StreamStats:
    received: int = 0
    accepted: int = 0
    late: int = 0
    duplicates: int = 0
    dropped: int = 0
    malformed: int = 0
    sessions: int = 0
    _lat: deque = field(default_factory=lambda: deque(maxlen=2000), repr=False)
    _age: deque = field(default_factory=lambda: deque(maxlen=2000), repr=False)

    @staticmethod
    def _pct(d):
        if not d:
            return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "max": float("nan")}
        a = np.asarray(d)
        return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
                "p99": float(np.percentile(a, 99)), "max": float(a.max())}

    @property
    def latency_ms(self):
        """send -> receive (needs synced clocks across machines; exact on one host)."""
        return self._pct(self._lat)

    @property
    def age_ms(self):
        """camera capture -> receive."""
        return self._pct(self._age)

    def summary(self) -> str:
        lat, age = self.latency_ms, self.age_ms
        return (f"rx {self.received} acc {self.accepted} drop {self.dropped} late {self.late} dup {self.duplicates} "
                f"bad {self.malformed} | net p50 {lat['p50']:.1f} p99 {lat['p99']:.1f} ms | "
                f"capture->rx p50 {age['p50']:.1f} p99 {age['p99']:.1f} ms")


class StreamTracker:
    def __init__(self, stale_timeout: float = 0.5):
        self.stale_timeout = stale_timeout
        self.stats = StreamStats()
        self._session = None
        self._newest = None
        self._first = None
        self._seen: deque = deque()
        self._seen_set: set = set()
        self._last_accept_t = None

    def _remember(self, seq):
        self._seen.append(seq)
        self._seen_set.add(seq)
        if len(self._seen) > _WINDOW:
            self._seen_set.discard(self._seen.popleft())

    def accept(self, frame: P.LandmarkFrame, t_recv: float) -> bool:
        st = self.stats
        st.received += 1
        if frame.session != self._session:
            self._session, self._newest, self._first = frame.session, None, None
            self._seen.clear()
            self._seen_set.clear()
            st.sessions += 1
        s = frame.seq
        if s in self._seen_set:
            st.duplicates += 1
            return False
        if self._newest is not None and not seq_newer(s, self._newest):
            st.late += 1
            if seq_newer(s, self._first):
                st.dropped -= 1  # it had been counted as a gap
            else:                # older than anything seen: the range grows backwards
                st.dropped += (self._first - s) % _MOD - 1
                self._first = s
            self._remember(s)
            return False
        if self._newest is not None:
            st.dropped += (s - self._newest) % _MOD - 1
        else:
            self._first = s
        self._newest = s
        self._remember(s)
        st.accepted += 1
        st._lat.append((t_recv - frame.t_send) * 1e3)
        st._age.append((t_recv - frame.t_capture) * 1e3)
        self._last_accept_t = t_recv
        return True

    def note_malformed(self):
        self.stats.malformed += 1

    def is_stale(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return self._last_accept_t is None or now - self._last_accept_t > self.stale_timeout


class UdpReceiver:
    """Non-blocking UDP socket + StreamTracker. `poll()` drains everything queued and returns the newest
    accepted (frame, t_recv), or None. Optionally echoes an ack every `ack_every` accepted frames."""

    def __init__(self, host: str = "0.0.0.0", port: int = 9871, stale_timeout: float = 0.5,
                 ack_every: int = 0, rcvbuf: int = 1 << 20):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.port = self.sock.getsockname()[1]
        self.tracker = StreamTracker(stale_timeout)
        self.ack_every = ack_every

    def poll(self, timeout: float = 0.0):
        import select
        newest = None
        r, _, _ = select.select([self.sock], [], [], timeout)
        if not r:
            return None
        while True:
            try:
                data, addr = self.sock.recvfrom(4096)
            except (BlockingIOError, InterruptedError):
                break
            t_recv = time.time()
            try:
                frame = P.decode(data)
            except P.ProtocolError:
                self.tracker.note_malformed()
                continue
            if self.tracker.accept(frame, t_recv):
                newest = (frame, t_recv)
                if self.ack_every and self.tracker.stats.accepted % self.ack_every == 0:
                    try:
                        self.sock.sendto(P.encode_ack(frame.session, frame.seq, frame.t_send, t_recv), addr)
                    except OSError:
                        pass
        return newest

    def close(self):
        self.sock.close()
