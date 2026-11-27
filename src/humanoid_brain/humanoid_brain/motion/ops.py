"""Voice-edit operations on clips: exact, serialisable, undoable.

Ops are pure math on joint trajectories. They never clip to joint limits; the safety filter does that
downstream, so a chain of edits stays exactly reversible. Invertible ops implement `inverse()`
(speed, amplitude, mirror, reverse). The others (mask, loop, trim) return None and are undone exactly
by `EditStack`, which recomputes from the untouched base clip.

Voice phrase -> op (the parser maps phrases to these; see humanoid_brain later):
  "faster" / "slower" / "twice as fast"   Speed(f)
  "bigger" / "smaller"                     Amplitude(f)
  "mirror it" / "other hand"               Mirror()
  "only the left arm/hand"                 Mask(keep=["left_arm"])
  "three times" / "loop it"                Loop(n)
  "backwards"                              Reverse()
  "just the first second"                  Trim(0, 1)
"""
from __future__ import annotations

import math
import re

import numpy as np

from humanoid_common.clip import Clip

# ------------------------------------------------------------------ joint groups
_GROUP_PATTERNS = {
    "left_arm": r"^left_(shoulder|elbow|wrist|hand)_",
    "right_arm": r"^right_(shoulder|elbow|wrist|hand)_",
    "left_wrist": r"^left_wrist_",
    "right_wrist": r"^right_wrist_",
    "left_fingers": r"^left_hand_",
    "right_fingers": r"^right_hand_",
    "left_leg": r"^left_(hip|knee|ankle)_",
    "right_leg": r"^right_(hip|knee|ankle)_",
    "waist": r"^waist_",
    "head": r"^neck_",
}
_ALIASES = {
    "arms": ["left_arm", "right_arm"], "legs": ["left_leg", "right_leg"], "torso": ["waist"], "neck": ["head"],
    "upper_body": ["left_arm", "right_arm", "waist", "head"], "all": list(_GROUP_PATTERNS),
}
GROUPS = sorted(list(_GROUP_PATTERNS) + list(_ALIASES))


def _expand(groups):
    out = []
    for g in groups:
        if g in _ALIASES:
            out += _expand(_ALIASES[g])
        elif g in _GROUP_PATTERNS:
            out.append(g)
        else:
            raise ValueError(f"unknown body group {g!r}; known: {GROUPS}")
    return out


def joints_in_groups(joint_names, groups):
    pats = [re.compile(_GROUP_PATTERNS[g]) for g in _expand(groups)]
    return [n for n in joint_names if any(p.search(n) for p in pats)]


# ------------------------------------------------------------------ mirror convention
def mirror_name(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


def mirror_sign(name: str) -> float:
    """Reflection in the sagittal (x-z) plane negates rotations about x (roll) and z (yaw); rotations
    about y (pitch, elbow, knee) are unchanged. Dex3 finger joints have mirrored limits on the two
    hands (axis z / mirrored y), so they negate, except thumb_0 whose limits are symmetric (y axis)."""
    base = name.split("_", 1)[1] if name.startswith(("left_", "right_")) else name
    if base.startswith("hand_"):
        return 1.0 if "thumb_0" in base else -1.0
    return -1.0 if ("_roll" in base or "_yaw" in base) else 1.0


def _pos(x, name):
    x = float(x)
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {x}")
    return x


# ------------------------------------------------------------------ ops
class Op:
    name = "op"

    def apply(self, clip: Clip) -> Clip:
        raise NotImplementedError

    def inverse(self):
        return None

    def to_dict(self) -> dict:
        return {"op": self.name}

    def __repr__(self):
        return f"{type(self).__name__}({self.to_dict()})"


class Speed(Op):
    name = "speed"

    def __init__(self, factor):
        self.factor = _pos(factor, "speed factor")

    def apply(self, c):
        return c.replace(times=c.times / self.factor)

    def inverse(self):
        return Speed(1.0 / self.factor)

    def to_dict(self):
        return {"op": self.name, "factor": self.factor}


class Amplitude(Op):
    """q' = ref + f (q - ref); ref = first frame (default, keeps the start pose) or the clip mean."""
    name = "amplitude"

    def __init__(self, factor, about="first"):
        self.factor = _pos(factor, "amplitude factor")
        if about not in ("first", "mean"):
            raise ValueError("about must be 'first' or 'mean'")
        self.about = about

    def _ref(self, c):
        return c.positions[0] if self.about == "first" else c.positions.mean(axis=0)

    def apply(self, c):
        ref = self._ref(c)
        return c.replace(positions=ref + self.factor * (c.positions - ref))

    def inverse(self):
        return Amplitude(1.0 / self.factor, self.about)

    def to_dict(self):
        return {"op": self.name, "factor": self.factor, "about": self.about}


class Mirror(Op):
    name = "mirror"

    def apply(self, c):
        names = c.joint_names
        missing = [mirror_name(n) for n in names if mirror_name(n) not in names]
        if missing:
            raise ValueError(f"cannot mirror: counterpart joints missing {missing[:3]}")
        q = np.empty_like(c.positions)
        for j, n in enumerate(names):
            src = c.index(mirror_name(n))
            q[:, j] = mirror_sign(n) * c.positions[:, src]
        return c.replace(positions=q)

    def inverse(self):
        return Mirror()


class Reverse(Op):
    name = "reverse"

    def apply(self, c):
        return c.replace(times=c.duration - c.times[::-1], positions=c.positions[::-1].copy())

    def inverse(self):
        return Reverse()


class Mask(Op):
    """Keep motion only on `keep` body groups; every other joint holds the clip's first frame
    (rest='first') or 0 (rest='zero')."""
    name = "mask"

    def __init__(self, keep, rest="first"):
        self.keep = [keep] if isinstance(keep, str) else list(keep)
        _expand(self.keep)  # validate
        if rest not in ("first", "zero"):
            raise ValueError("rest must be 'first' or 'zero'")
        self.rest = rest

    def apply(self, c):
        keep = set(joints_in_groups(c.joint_names, self.keep))
        if not keep:
            raise ValueError(f"clip has no joints in {self.keep}")
        q = c.positions.copy()
        for j, n in enumerate(c.joint_names):
            if n not in keep:
                q[:, j] = c.positions[0, j] if self.rest == "first" else 0.0
        return c.replace(positions=q)

    def to_dict(self):
        return {"op": self.name, "keep": list(self.keep), "rest": self.rest}


class Loop(Op):
    name = "loop"

    def __init__(self, n):
        if int(n) != n or n < 1:
            raise ValueError("loop count must be an integer >= 1")
        self.n = int(n)

    def apply(self, c):
        period = c.duration + c.dt
        t = np.concatenate([c.times + k * period for k in range(self.n)])
        return c.replace(times=t, positions=np.tile(c.positions, (self.n, 1)))

    def to_dict(self):
        return {"op": self.name, "n": self.n}


class Trim(Op):
    """Keep [t0, t1] (s). Samples inside are kept exactly; non-sample endpoints are interpolated."""
    name = "trim"

    def __init__(self, t0, t1):
        self.t0, self.t1 = float(t0), float(t1)
        if not (math.isfinite(self.t0) and math.isfinite(self.t1)) or self.t0 < 0 or self.t1 <= self.t0:
            raise ValueError("need 0 <= t0 < t1")

    def apply(self, c):
        eps = 1e-9
        t1 = min(self.t1, c.duration)
        if self.t0 >= t1:
            raise ValueError("trim window outside the clip")
        inside = (c.times >= self.t0 - eps) & (c.times <= t1 + eps)
        t, q = list(c.times[inside]), list(c.positions[inside])
        if not t or t[0] > self.t0 + eps:
            t.insert(0, self.t0)
            q.insert(0, c.sample(self.t0))
        if t[-1] < t1 - eps:
            t.append(t1)
            q.append(c.sample(t1))
        if len(t) < 2:
            raise ValueError("trim window too short")
        return c.replace(times=np.array(t), positions=np.array(q))

    def to_dict(self):
        return {"op": self.name, "t0": self.t0, "t1": self.t1}


_OPS = {cls.name: cls for cls in (Speed, Amplitude, Mirror, Reverse, Mask, Loop, Trim)}


def op_from_dict(d: dict) -> Op:
    d = dict(d)
    name = d.pop("op", None)
    if name not in _OPS:
        raise ValueError(f"unknown op {name!r}; known: {sorted(_OPS)}")
    try:
        return _OPS[name](**d)
    except TypeError as e:
        raise ValueError(f"bad parameters for {name}: {e}") from None


# ------------------------------------------------------------------ multi-clip
def blend(a: Clip, b: Clip, w: float) -> Clip:
    """(1 - w) a + w b, with b time-normalised onto a's timeline (same joint set required)."""
    w = float(w)
    if not 0.0 <= w <= 1.0:
        raise ValueError("blend weight must be in [0, 1]")
    if set(a.joint_names) != set(b.joint_names):
        raise ValueError("blend needs the same joints in both clips")
    b = b.reorder(a.joint_names)
    tb = a.times / a.duration * b.duration if a.duration > 0 else np.zeros_like(a.times)
    qb = b.sample(tb).reshape(a.positions.shape)
    return a.replace(positions=(1.0 - w) * a.positions + w * qb, meta={**a.meta, "blend": w})


def _min_jerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def sequence(clips, transition: float = 0.3) -> Clip:
    """Concatenate clips; between consecutive clips a minimum-jerk transition of `transition` s runs from
    the last pose of one to the first pose of the next (sampled at the earlier clip's rate)."""
    clips = list(clips)
    if not clips:
        raise ValueError("no clips")
    names = clips[0].joint_names
    out_t, out_q = [clips[0].times], [clips[0].positions]
    t_end = clips[0].duration
    for prev, nxt in zip(clips, clips[1:]):
        if set(nxt.joint_names) != set(names):
            raise ValueError("sequence needs the same joints in every clip")
        nxt = nxt.reorder(names)
        T = float(transition) if transition > 0 else prev.dt
        m = max(int(round(T / prev.dt)) - 1, 0)
        if m:
            s = np.arange(1, m + 1) / (m + 1)
            q0, q1 = prev.positions[-1], nxt.positions[0]
            out_t.append(t_end + T * s)
            out_q.append(q0 + np.outer(_min_jerk(s), q1 - q0))
        out_t.append(t_end + T + nxt.times)
        out_q.append(nxt.positions)
        t_end = t_end + T + nxt.duration
    return Clip(names, np.concatenate(out_t), np.vstack(out_q), meta={"sequence": len(clips)})


# ------------------------------------------------------------------ edit history
class EditStack:
    """Base clip + op list. `current` is always recomputed from the base, so undo/redo are exact."""

    def __init__(self, base: Clip):
        self.base = base
        self.ops: list = []
        self._redo: list = []
        self._cache = base

    def _recompute(self):
        c = self.base
        for op in self.ops:
            c = op.apply(c)
        self._cache = c

    @property
    def current(self) -> Clip:
        return self._cache

    def push(self, op: Op) -> Clip:
        new = op.apply(self._cache)          # validate before committing to history
        self.ops.append(op)
        self._redo.clear()
        self._cache = new
        return new

    def undo(self) -> Clip:
        if not self.ops:
            raise IndexError("nothing to undo")
        self._redo.append(self.ops.pop())
        self._recompute()
        return self._cache

    def redo(self) -> Clip:
        if not self._redo:
            raise IndexError("nothing to redo")
        self.ops.append(self._redo.pop())
        self._recompute()
        return self._cache

    def to_dicts(self):
        return [op.to_dict() for op in self.ops]
