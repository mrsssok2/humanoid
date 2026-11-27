"""Text-to-motion interface + a stub backed by a small built-in library.

`TextToMotion.generate(text) -> T2MResult | None` is the seam where a pre-trained model (MoMask /
T2M-GPT on HumanML3D; research-only licence) will plug in. That model will output SMPL-skeleton
joint positions, which get retargeted to robot joints. The stub returns hand-designed clips for six
motions so the rest of the pipeline (picker, edits, safety, mock robot) runs end to end now.

Built-in clips are designed as arm *direction* keyframes (torso frame) and solved with the same IK as
camera mode (`solve_arm_directions`), so they respect the real G1+ kinematics. One-arm motions use the
right arm; "left" in the text mirrors them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .motion import Clip, Mirror
from .paths import G1PL_URDF
from .safety import UPPER_BODY_JOINTS

BUILTIN_MOTIONS = ("wave", "clap", "bow", "point", "raise_arms", "dance")
PAST_TENSE = {"wave": "waved", "clap": "clapped", "bow": "bowed", "point": "pointed",
              "raise_arms": "raised my arms", "dance": "danced"}
PROGRESSIVE = {"wave": "waving", "clap": "clapping", "bow": "bowing", "point": "pointing",
               "raise_arms": "raising my arms", "dance": "dancing"}
_KEYWORDS = [  # order matters: first match wins
    ("raise_arms", r"\b(raise|lift|put up)\b.*\b(arms?|hands?)\b|\b(arms|hands) up\b|\bhands in the air\b"),
    ("wave", r"\bwav(e|es|ing)\b|\bsay (hi|hello|bye|goodbye)\b|\bgreet\b"),
    ("clap", r"\bclap(s|ping)?\b|\bapplaud\b"),
    ("bow", r"\bbow(s|ing)?\b"),
    ("point", r"\bpoint(s|ing)?\b"),
    ("dance", r"\bdanc(e|es|ing)\b|\bboogie\b|\bgroove\b"),
]
ONE_ARM = {"wave", "point"}


@dataclass
class T2MResult:
    clip: Clip
    motion: str          # canonical name of what was generated
    mirrored: bool
    source: str          # "builtin" (stub) or a model id later


class TextToMotion(Protocol):
    def generate(self, text: str) -> T2MResult | None: ...


def _min_jerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _u(*v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class StubT2M:
    """Deterministic built-in clips. `generate` matches canonical names or keywords in free text."""

    def __init__(self, urdf=G1PL_URDF, fps: float = 30.0):
        from humanoid_teleop.retarget import RetargetConfig, Retargeter
        self.fps = fps
        self._rt = Retargeter(RetargetConfig(urdf, smoothing=False))
        self._cache: dict[str, Clip] = {}

    # ------------------------------------------------------------ public
    def match(self, text: str) -> tuple[str, bool] | None:
        t = text.lower().replace("_", " ")
        for name, pat in _KEYWORDS:
            if t.strip() == name.replace("_", " ") or re.search(pat, t):
                left = bool(re.search(r"\bleft\b", t)) and name in ONE_ARM
                return name, left
        return None

    def generate(self, text: str) -> T2MResult | None:
        m = self.match(text)
        if m is None:
            return None
        name, left = m
        if name not in self._cache:
            self._cache[name] = getattr(self, f"_make_{name}")()
        clip = self._cache[name]
        if left:
            clip = Mirror().apply(clip)
        return T2MResult(clip.replace(meta={"motion": name, "mirrored": left}), name, left, "builtin")

    # ------------------------------------------------------------ construction helpers
    def _arm(self, side, upper, fore, hand=None, palm=None, prev=None):
        from humanoid_teleop.retarget.retargeter import solve_arm_directions
        return solve_arm_directions(self._rt, side, upper, fore, hand, palm, prev)

    def _build(self, keys):
        """keys: list of (duration_to_reach_s, {joint: value}); first key is the start (duration ignored).
        Minimum-jerk between keys; unspecified joints are 0."""
        names = list(UPPER_BODY_JOINTS)
        K = [np.array([k.get(n, 0.0) for n in names]) for _, k in keys]
        t, q, t0 = [0.0], [K[0]], 0.0
        for (dur, _), a, b in zip(keys[1:], K, K[1:]):
            n = max(int(round(dur * self.fps)), 1)
            s = np.arange(1, n + 1) / n
            t += list(t0 + dur * s)
            q += list(a + np.outer(_min_jerk(s), b - a))
            t0 += dur
        return Clip(names, np.array(t), np.array(q))

    # ------------------------------------------------------------ the six motions
    def _make_wave(self):
        up = _u(0.25, -0.8, 0.1)
        keys = [(0, {})]
        prev = None
        for i, a in enumerate([0.0, 0.3, -0.3, 0.3, -0.3, 0.0]):
            fore = _u(0.15, -np.sin(a), np.cos(a))
            prev = self._arm("right", up, fore, fore, palm=(1, 0, 0), prev=prev)
            keys.append((1.1 if i == 0 else 0.65, prev))
        keys.append((1.1, {}))
        return self._build(keys)

    def _make_point(self):
        d = _u(1.0, -0.15, 0.1)
        q = self._arm("right", d, d, d, palm=(0, 1, 0))
        return self._build([(0, {}), (1.3, q), (1.2, q), (1.3, {})])

    def _make_raise_arms(self):
        ql = self._arm("left", _u(0.1, 0.25, 1), _u(0.1, 0.25, 1), palm=(0, -1, 0))
        qr = self._arm("right", _u(0.1, -0.25, 1), _u(0.1, -0.25, 1), palm=(0, 1, 0))
        q = {**ql, **qr}
        return self._build([(0, {}), (2.0, q), (1.0, q), (2.0, {})])

    def _make_clap(self):
        def pose(fy):
            ql = self._arm("left", _u(0.75, 0.15, -0.65), _u(0.85, -fy, 0.25), palm=(0, -1, 0))
            qr = self._arm("right", _u(0.75, -0.15, -0.65), _u(0.85, fy, 0.25), palm=(0, 1, 0))
            return {**ql, **qr}
        apart, together = pose(0.0), pose(0.3)
        keys = [(0, {}), (1.0, apart)]
        for _ in range(3):
            keys += [(0.35, together), (0.35, apart)]
        keys.append((1.0, {}))
        return self._build(keys)

    def _make_bow(self):
        b = {"waist_pitch_joint": 0.45, "neck_pitch_joint": 0.3}
        return self._build([(0, {}), (1.2, b), (0.8, b), (1.2, {})])

    def _make_dance(self):
        def beat(s):  # s = +1: left arm up, right out; s = -1 mirrored
            up_side, out_side = ("left", "right") if s > 0 else ("right", "left")
            sy = 1 if s > 0 else -1
            q = self._arm(up_side, _u(0.3, 0.5 * sy, 0.8), _u(0.3, 0.5 * sy, 0.8))
            q.update(self._arm(out_side, _u(0.2, -1.0 * sy, -0.3), _u(0.4, -0.4 * sy, 0.8)))
            q.update({"waist_yaw_joint": 0.25 * sy, "neck_yaw_joint": 0.2 * sy})
            return q
        a, b = beat(+1), beat(-1)
        return self._build([(0, {}), (1.4, a), (1.2, b), (1.2, a), (1.2, b), (1.2, a), (1.4, {})])
