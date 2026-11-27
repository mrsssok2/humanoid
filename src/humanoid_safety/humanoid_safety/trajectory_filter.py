"""Offline safety filter for every outgoing upper-body trajectory (pure Python + numpy).

`SafetyFilter.check(clip, start)` -> Verdict(ok, rule, reason, t). `prepare(clip, start)` additionally returns
the trajectory that would actually be sent (minimum-jerk approach from `start` + the clip), which is what gets
checked. Rules, in order:
  invalid         unknown joint names, non-finite values, < 2 frames
  joint_limit     URDF limits, plus stricter safety limits (elbow <= pi/2: no hyperextension; URDF allows 2.09)
  velocity        per-joint caps (rad/s), far below the URDF motor limits (20-37 rad/s)
  self_collision  capsules from URDF FK: forearm/hand vs torso, head, pelvis; arm vs other arm
Not modelled (honest limits): thighs (the G1 hands rest against them when hanging), fingers, accelerations,
torque/dynamics, balance. Legs are assumed locked (fixed base).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from humanoid_common.clip import Clip
from .config import SafetyConfig, load_safety_config
from humanoid_common.paths import G1PL_URDF

_ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
UPPER_BODY_JOINTS = tuple([f"{s}_{j}_joint" for s in ("left", "right") for j in _ARM]
                          + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "neck_pitch_joint", "neck_yaw_joint"])
WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")

# Every clamp comes from config/safety.yaml (humanoid_safety.config). Module-level views of the DEFAULT file are
# kept for existing imports; a SafetyFilter built with another config uses that config instead.
_DEFAULT = load_safety_config(known_joints=UPPER_BODY_JOINTS)
SAFETY_LIMITS = dict(_DEFAULT.joint_limits)         # (lower, upper) overrides, rad
VELOCITY_CAPS = dict(_DEFAULT.velocity_caps)        # rad/s per joint group
APPROACH_SPEED_FRACTION = _DEFAULT.approach_speed_fraction

# capsule radii (m)
R_UPPER, R_FORE, R_HAND = 0.035, 0.033, 0.04
TORSO = ((0.0, 0.0, 0.02), (0.0, 0.0, 0.30), 0.09)      # torso_link frame
HEAD = ((0.01, 0.0, 0.36), (0.02, 0.0, 0.47), 0.085)    # torso_link frame (neck rotation ignored)
PELVIS = ((0.0, -0.07, -0.05), (0.0, 0.07, -0.05), 0.07)  # pelvis frame
HAND_LENGTH = 0.10


@dataclass
class Verdict:
    ok: bool
    rule: str = ""
    reason: str = ""
    t: float | None = None

    def __bool__(self):
        return self.ok


def _vcap(name):
    """Velocity cap from the DEFAULT config (kept for old imports; prefer SafetyFilter.vcap)."""
    return _DEFAULT.vcap(name)


def seg_seg_distance(p1, q1, p2, q2):
    """Closest distance between segments p1q1 and p2q2 (Ericson, Real-Time Collision Detection 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a <= 1e-12 and e <= 1e-12:
        return float(np.linalg.norm(r))
    if a <= 1e-12:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e <= 1e-12:
            s, t = np.clip(-c / a, 0, 1), 0.0
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


class SafetyFilter:
    def __init__(self, urdf=G1PL_URDF, config: SafetyConfig | str | None = None):
        from humanoid_common.kinematics import URDFModel
        self.config = (config if isinstance(config, SafetyConfig)
                       else _DEFAULT if config is None else load_safety_config(config, known_joints=UPPER_BODY_JOINTS))
        self.model = URDFModel(urdf)
        lim = self.model.limits()
        self.limits = {}
        for n in UPPER_BODY_JOINTS:
            lo, hi = lim[n]
            slo, shi = self.config.joint_limits.get(n, (None, None))
            self.limits[n] = (lo if slo is None else max(lo, slo), hi if shi is None else min(hi, shi))
        self.waist = self.model.chain("pelvis", "torso_link")
        self.arms = {s: self.model.chain("torso_link", f"{s}_wrist_yaw_link") for s in ("left", "right")}

    def vcap(self, name: str) -> float:
        return self.config.vcap(name)

    # ------------------------------------------------------------ public
    def check(self, clip: Clip, start: dict | None = None) -> Verdict:
        return self.prepare(clip, start)[1]

    def prepare(self, clip: Clip, start: dict | None = None):
        """Returns (trajectory to send or None, Verdict)."""
        v = self._valid(clip)
        if not v:
            return None, v
        traj = self._with_approach(clip.reorder(list(UPPER_BODY_JOINTS)), start)
        for rule in (self._limits, self._velocity, self._collision):
            v = rule(traj)
            if not v:
                return None, v
        return traj, Verdict(True)

    # ------------------------------------------------------------ rules
    def _valid(self, clip):
        unknown = sorted(set(clip.joint_names) - set(UPPER_BODY_JOINTS))
        if unknown:
            return Verdict(False, "invalid", f"unknown joints {unknown[:3]}")
        missing = sorted(set(UPPER_BODY_JOINTS) - set(clip.joint_names))
        if missing:
            return Verdict(False, "invalid", f"missing joints {missing[:3]}")
        if clip.n_frames < 2 or not (np.all(np.isfinite(clip.positions)) and np.all(np.isfinite(clip.times))):
            return Verdict(False, "invalid", "non-finite values or fewer than 2 frames")
        return Verdict(True)

    def _with_approach(self, clip, start):
        if not start:
            return clip
        s = np.array([float(start.get(n, 0.0)) for n in clip.joint_names])
        delta = clip.positions[0] - s
        if np.max(np.abs(delta)) < 1e-3:
            return clip
        caps = np.array([self.vcap(n) for n in clip.joint_names]) * self.config.approach_speed_fraction
        T = max(float(np.max(1.875 * np.abs(delta) / caps)), 0.2)   # min-jerk peak speed = 1.875 * delta / T
        n = max(int(np.ceil(T / clip.dt)), 2)
        u = np.arange(n) / n
        mj = 10 * u**3 - 15 * u**4 + 6 * u**5
        q = s + np.outer(mj, delta)
        return Clip(clip.joint_names, np.concatenate([u * T, T + clip.times]), np.vstack([q, clip.positions]),
                    meta={**clip.meta, "approach_s": T})

    def _limits(self, c):
        for j, n in enumerate(c.joint_names):
            lo, hi = self.limits[n]
            col = c.positions[:, j]
            bad = np.nonzero((col < lo - 1e-6) | (col > hi + 1e-6))[0]
            if len(bad):
                k = bad[0]
                return Verdict(False, "joint_limit", f"{n} would reach {col[k]:.2f} rad, allowed [{lo:.2f}, {hi:.2f}]",
                               float(c.times[k]))
        return Verdict(True)

    def _velocity(self, c):
        v = np.abs(np.diff(c.positions, axis=0)) / np.diff(c.times)[:, None]
        for j, n in enumerate(c.joint_names):
            cap = self.vcap(n)
            k = int(np.argmax(v[:, j]))
            if v[k, j] > cap * (1 + 1e-6):
                return Verdict(False, "velocity", f"{n} would move at {v[k, j]:.1f} rad/s, cap {cap:.1f} rad/s",
                               float(c.times[k]))
        return Verdict(True)

    def capsules(self, q: dict):
        """World (pelvis-frame) capsules for one pose: dict name -> (p, q, radius)."""
        Tw = self.waist.fk([q[n] for n in WAIST]).tip
        to_p = lambda T, x: T[:3, :3] @ np.asarray(x, float) + T[:3, 3]  # noqa: E731
        caps = {"torso": (to_p(Tw, TORSO[0]), to_p(Tw, TORSO[1]), TORSO[2]),
                "head": (to_p(Tw, HEAD[0]), to_p(Tw, HEAD[1]), HEAD[2]),
                "pelvis": (np.array(PELVIS[0]), np.array(PELVIS[1]), PELVIS[2])}
        for s, ch in self.arms.items():
            fr = ch.fk([q[n] for n in ch.joint_names])
            sh, el, wr = (to_p(Tw, fr.joint_origin(f"{s}_{k}_joint")) for k in ("shoulder_roll", "elbow", "wrist_roll"))
            tip = to_p(Tw, fr.tip[:3, 3] + fr.tip[:3, 0] * HAND_LENGTH)
            caps[f"{s}_upper"] = (sh, el, R_UPPER)
            caps[f"{s}_fore"] = (el, wr, R_FORE)
            caps[f"{s}_hand"] = (wr, tip, R_HAND)
        return caps

    PAIRS = ([(f"{s}_{p}", b) for s in ("left", "right") for p in ("fore", "hand") for b in ("torso", "head", "pelvis")]
             + [(f"left_{a}", f"right_{b}") for a in ("upper", "fore", "hand") for b in ("upper", "fore", "hand")])

    def min_clearance(self, q: dict):
        caps = self.capsules(q)
        best = (np.inf, None)
        for a, b in self.PAIRS:
            pa, qa, ra = caps[a]
            pb, qb, rb = caps[b]
            d = seg_seg_distance(pa, qa, pb, qb) - ra - rb
            if d < best[0]:
                best = (d, (a, b))
        return best

    def _collision(self, c):
        for k in range(c.n_frames):
            d, pair = self.min_clearance(dict(zip(c.joint_names, c.positions[k])))
            if d < 0:
                return Verdict(False, "self_collision",
                               f"{pair[0].replace('_', ' ')} would hit {pair[1].replace('_', ' ')} at t={c.times[k]:.2f} s",
                               float(c.times[k]))
        return Verdict(True)
