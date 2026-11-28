"""MediaPipe world landmarks -> humanoid joint angles (camera mode core).

Pure Python + numpy. Method:
  * torso: chest frame (shoulders) relative to pelvis frame (hips) -> waist yaw/roll/pitch (exact,
    the G1 waist is Rz Rx Ry with no origin rotations), clipped to limits;
  * arms: *direction matching* IK on the real URDF chain (torso_link -> wrist_yaw_link, 7 DoF):
    match upper-arm, forearm, hand-direction and palm-normal unit vectors, expressed in the robot's
    *actual* (clipped) torso frame so arms keep their world direction when the waist saturates.
    Damped least squares with an analytic geometric Jacobian, box-projected onto joint limits,
    warm-started from the previous frame, multi-seed restart when the warm start is poor;
  * head: head frame from ears + nose relative to torso -> neck pitch/yaw (G1+ only);
  * fingers (optional MediaPipe Hands): per-finger curl in [0, 1] for Dex3 / the prosthetic hand;
  * One Euro filter on the output joint vector, then a final clip to limits.

Direction matching (not position matching) makes it independent of the user's bone lengths.
Known limits: no self-collision handling here (that is humanoid_safety's job), the hand/palm
vectors from Pose-only landmarks are noisy, and everything is verified on synthetic poses only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from os import PathLike

import numpy as np

from . import landmarks as L
from humanoid_common.kinematics import URDFModel
from .one_euro import OneEuroFilter

ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
NECK = ("neck_pitch_joint", "neck_yaw_joint")


@dataclass
class RetargetConfig:
    urdf_path: str | PathLike
    mirror: bool = False
    smoothing: bool = True
    use_torso: bool = True
    use_head: bool = True
    use_hands: bool = False
    min_visibility: float = 0.5
    torso_link: str = "torso_link"
    pelvis_link: str = "pelvis"
    # One Euro (on joint angles, rad)
    min_cutoff: float = 1.0
    beta: float = 0.3
    d_cutoff: float = 1.0
    # IK weights
    w_upper: float = 1.0
    w_fore: float = 1.0
    w_hand: float = 0.4
    w_palm: float = 0.3
    w_reg: float = 0.03
    max_iters: int = 30
    reseed_error_deg: float = 4.0
    seed_iters: int = 8             # coarse iterations per restart seed; only the best seed is refined
    reseed_cooldown: int = 10       # frames between multi-seed restarts (bounds worst-case frame time)
    head_pitch_offset: float = 0.0  # set by calibrate(): real faces have the nose below the ear line


@dataclass
class RetargetResult:
    joints: dict[str, float]
    valid: dict[str, bool]
    errors_deg: dict[str, float] = field(default_factory=dict)   # per arm: worst upper/forearm error
    hand_curl: dict[str, dict[str, float]] = field(default_factory=dict)


def _cross(a, b):
    """Row-wise cross product for (N, 3) / (3,) arrays; ~5x faster than np.cross for tiny inputs."""
    a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2]
    b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([a2 * b3 - a3 * b2, a3 * b1 - a1 * b3, a1 * b2 - a2 * b1], axis=-1)


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else None


def _frame_from_yz(y, z):
    """Right-handed rotation with given (approximate) y and z axes; y is kept exactly."""
    y = _unit(y)
    if y is None:
        return None
    z = z - np.dot(z, y) * y
    z = _unit(z)
    if z is None:
        return None
    return np.column_stack([np.cross(y, z), y, z])


class _ArmIK:
    def __init__(self, model: URDFModel, side: str, cfg: RetargetConfig):
        self.side, self.cfg = side, cfg
        self.chain = model.chain(cfg.torso_link, f"{side}_wrist_yaw_link")
        self.names = self.chain.joint_names
        expected = [f"{side}_{j}_joint" for j in ARM_JOINTS]
        if self.names != expected:
            raise ValueError(f"unexpected {side} arm chain {self.names}")
        self.lo, self.hi = self.chain.lower, self.chain.upper
        pos = {j.name: i for i, j in enumerate(self.chain.joints)}
        mov_pos = np.array([pos[n] for n in self.names])
        self.key = [f"{side}_shoulder_roll_joint", f"{side}_elbow_joint", f"{side}_wrist_roll_joint"]
        # mask[k, m] = movable joint m moves keypoint k (it lies strictly before the keypoint's joint)
        self.mask = np.array([[mp < pos[k] for mp in mov_pos] for k in self.key], float)
        self.palm_axis = np.array([0.0, -1.0, 0.0] if side == "left" else [0.0, 1.0, 0.0])
        sgn = 1.0 if side == "left" else -1.0
        # restart seeds: neutral, forward, side, up, across-body; elbow straight or bent
        seeds = []
        for sh in ([0, 0, 0], [-1.5, 0, 0], [0, sgn * 1.5, 0], [-2.9, 0, 0], [-1.2, -sgn * 0.5, sgn * 1.0]):
            for el in (0.0, 1.5):
                seeds.append(np.clip(np.array(sh + [el, 0, 0, 0], float), self.lo, self.hi))
        self.seeds = seeds
        self.frames_since_reseed = 10**9
        self.reseed_offset = 0
        self.first_reseed = True

    def _residual(self, q, tgt, w, want_jac=True):
        fr = self.chain.fk(q)
        P = np.array([fr.origins[k] for k in self.key])               # (3, 3) shoulder, elbow, wrist
        O = np.array([fr.origins[n] for n in self.names])             # (7, 3)
        A = np.array([fr.axes[n] for n in self.names])                # (7, 3)
        R = fr.tip[:3, :3]
        h = R[:, 0]
        n = R @ self.palm_axis
        res, jac = [], []
        for (i0, i1), t, wk in (((0, 1), tgt["upper"], w[0]), ((1, 2), tgt["fore"], w[1])):
            v = P[i1] - P[i0]
            ln = np.linalg.norm(v)
            d = v / ln
            res.append(wk * (d - t))
            if want_jac:
                # dP_k/dq_m = a_m x (P_k - o_m) for joints upstream of P_k
                J1 = _cross(A, P[i1] - O) * self.mask[i1][:, None]
                J0 = _cross(A, P[i0] - O) * self.mask[i0][:, None]
                Jv = (J1 - J0).T                                      # (3, 7)
                jac.append(wk * (np.eye(3) - np.outer(d, d)) @ Jv / ln)
        for vec, t, wk in ((h, tgt["hand"], w[2]), (n, tgt["palm"], w[3])):
            res.append(wk * (vec - t))
            if want_jac:
                jac.append(wk * _cross(A, vec).T)
        r = np.concatenate(res)
        return (r, np.vstack(jac) if want_jac else None, fr)

    def _solve_from(self, q0, tgt, w, q_ref, iters=None):
        q = q0.copy()
        wr = self.cfg.w_reg
        lam = 1e-3
        prev_cost = np.inf
        for _ in range(iters or self.cfg.max_iters):
            r, J, _ = self._residual(q, tgt, w)
            r_all = np.concatenate([r, wr * (q - q_ref)])
            cost = float(r_all @ r_all)
            if prev_cost - cost < 1e-7 * (1.0 + cost):  # stalled (converged, or pinned on a limit)
                break
            prev_cost = cost
            J_all = np.vstack([J, wr * np.eye(len(q))])
            H = J_all.T @ J_all + lam * np.eye(len(q))
            dq = -np.linalg.solve(H, J_all.T @ r_all)
            q_new = np.clip(q + dq, self.lo, self.hi)
            if np.max(np.abs(q_new - q)) < 1e-5:
                q = q_new
                break
            q = q_new
        r, _, fr = self._residual(q, tgt, w, want_jac=False)
        return q, float(r @ r), fr

    def errors_deg(self, fr, tgt):
        P = [fr.origins[k] for k in self.key]
        out = []
        for d, t in ((P[1] - P[0], tgt["upper"]), (P[2] - P[1], tgt["fore"])):
            c = np.dot(d, t) / np.linalg.norm(d)
            out.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
        return max(out)

    def solve(self, tgt, w, q_prev):
        """Warm start from the previous frame; if that is poor (local minimum / big jump), restart from
        fixed seeds coarse-to-fine, at most once every `reseed_cooldown` frames."""
        cfg = self.cfg
        q_ref = q_prev if q_prev is not None else np.zeros(len(self.names))
        self.frames_since_reseed += 1
        cands = []
        if q_prev is not None:
            q, c, fr = self._solve_from(q_prev, tgt, w, q_ref)
            err = self.errors_deg(fr, tgt)
            if err < cfg.reseed_error_deg or self.frames_since_reseed < cfg.reseed_cooldown:
                return q, err
            cands.append((c, q))
        self.frames_since_reseed = -self.reseed_offset if self.first_reseed else 0
        self.first_reseed = False
        for s in self.seeds:
            q, c, _ = self._solve_from(s, tgt, w, q_ref, iters=cfg.seed_iters)
            cands.append((c, q))
        _, q0 = min(cands, key=lambda x: x[0] + 1e-3 * float(np.sum((x[1] - q_ref) ** 2)))
        q, _, fr = self._solve_from(q0, tgt, w, q_ref)
        return q, self.errors_deg(fr, tgt)


class Retargeter:
    def __init__(self, cfg: RetargetConfig):
        self.cfg = cfg
        self.model = URDFModel(cfg.urdf_path)
        self.limits = self.model.limits()
        self.arms = {s: _ArmIK(self.model, s, cfg) for s in ("left", "right")}
        # de-phase restarts so the two arms rarely pay for a multi-seed restart on the same frame
        self.arms["right"].reseed_offset = cfg.reseed_cooldown // 2
        self.has_waist = all(n in self.model.joints for n in WAIST)
        self.has_neck = all(n in self.model.joints for n in NECK)
        if self.has_waist:
            self.waist_chain = self.model.chain(cfg.pelvis_link, cfg.torso_link)
            assert self.waist_chain.joint_names == list(WAIST), self.waist_chain.joint_names
        if self.has_neck:
            self.neck_chain = self.model.chain(cfg.torso_link, "head_link")
            assert self.neck_chain.joint_names == list(NECK), self.neck_chain.joint_names
            # fixed rotation torso -> first neck joint frame (identity on g1_pl, kept for generality)
            R = np.eye(3)
            for j in self.neck_chain.joints:
                R = R @ j.origin[:3, :3]
                if j.movable:
                    break
            self._R_head_base = R
        self.out_names = [n for s in ("left", "right") for n in self.arms[s].names]
        if self.has_waist:
            self.out_names += list(WAIST)
        if self.has_neck:
            self.out_names += list(NECK)
        self._lo = np.array([self.limits[n][0] for n in self.out_names])
        self._hi = np.array([self.limits[n][1] for n in self.out_names])
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self._q_arm = {"left": None, "right": None}
        for arm in self.arms.values():
            arm.frames_since_reseed = 10**9
            arm.first_reseed = True
        self._raw = dict.fromkeys(self.out_names, 0.0)
        self._R_pelvis = np.eye(3)
        self._filter = OneEuroFilter(self.cfg.min_cutoff, self.cfg.beta, self.cfg.d_cutoff)

    def calibrate(self, world_landmarks, visibility=None):
        """Capture a neutral 'look straight ahead' frame: stores the head pitch offset."""
        P, vis = self._prepare(world_landmarks, visibility)
        Rh = self._head_frame(P, vis)
        Rp = self._pelvis_frame(P, vis)
        Rc = self._chest_frame(P, vis)
        if Rh is not None and Rc is not None:
            R = Rc.T @ Rh
            self.cfg.head_pitch_offset = float(np.arctan2(R[0, 2], R[2, 2]))
        return Rp is not None

    # ------------------------------------------------------------------ geometry helpers
    def _prepare(self, lm, vis):
        P = L.mp_to_robot(np.asarray(lm, float).reshape(L.NUM_POSE, 3))
        vis = np.ones(L.NUM_POSE) if vis is None else np.asarray(vis, float).copy()
        vis[~np.all(np.isfinite(P), axis=1)] = 0.0
        if self.cfg.mirror:
            P, vis = L.mirror_pose(P, vis)
        return P, vis

    def _ok(self, vis, idx):
        return bool(np.all(vis[list(idx)] >= self.cfg.min_visibility))

    def _pelvis_frame(self, P, vis):
        if not self._ok(vis, (L.L_HIP, L.R_HIP)):
            return None
        y = P[L.L_HIP] - P[L.R_HIP]
        y[2] = 0.0  # robot pelvis stays upright (legs are not retargeted in camera mode)
        return _frame_from_yz(y, np.array([0.0, 0.0, 1.0]))

    def _chest_frame(self, P, vis):
        if not self._ok(vis, (L.L_HIP, L.R_HIP, L.L_SHOULDER, L.R_SHOULDER)):
            return None
        up = 0.5 * (P[L.L_SHOULDER] + P[L.R_SHOULDER]) - 0.5 * (P[L.L_HIP] + P[L.R_HIP])
        return _frame_from_yz(P[L.L_SHOULDER] - P[L.R_SHOULDER], up)

    def _head_frame(self, P, vis):
        if not self._ok(vis, (L.NOSE, L.L_EAR, L.R_EAR)):
            return None
        y = P[L.L_EAR] - P[L.R_EAR]
        fwd = P[L.NOSE] - 0.5 * (P[L.L_EAR] + P[L.R_EAR])
        yu = _unit(y)
        if yu is None:
            return None
        x = _unit(fwd - np.dot(fwd, yu) * yu)
        if x is None:
            return None
        return np.column_stack([x, yu, np.cross(x, yu)])

    def _clip(self, name, v):
        lo, hi = self.limits[name]
        return float(np.clip(v, lo, hi))

    # ------------------------------------------------------------------ main entry
    def retarget(self, world_landmarks, visibility=None, t: float = 0.0, hands=None, waist=None, pelvis=None) -> RetargetResult:
        """waist / pelvis (optional, hip sway): fixed waist values (clipped) and a fixed pelvis frame (the operator's
        neutral one), so the arms are expressed through the robot's swayed torso, not the operator's current pelvis."""
        cfg = self.cfg
        P, vis = self._prepare(world_landmarks, visibility)
        valid = {"left_arm": False, "right_arm": False, "torso": False, "head": False}
        errors, curls = {}, {}

        # --- pelvis / torso
        Rp = self._pelvis_frame(P, vis)
        if Rp is not None:
            self._R_pelvis = Rp
        Rp = self._R_pelvis if pelvis is None else np.asarray(pelvis, float)
        if self.has_waist:
            if waist is not None:
                for n in WAIST:
                    self._raw[n] = self._clip(n, float(waist[n]))
                valid["torso"] = True
            elif cfg.use_torso:
                Rc = self._chest_frame(P, vis)
                if Rc is not None:
                    R = Rp.T @ Rc  # = Rz(yaw) Rx(roll) Ry(pitch)
                    roll = np.arcsin(np.clip(R[2, 1], -1, 1))
                    pitch = np.arctan2(-R[2, 0], R[2, 2])
                    yaw = np.arctan2(-R[0, 1], R[1, 1])
                    for n, v in zip(WAIST, (yaw, roll, pitch)):
                        self._raw[n] = self._clip(n, v)
                    valid["torso"] = True
            else:
                for n in WAIST:
                    self._raw[n] = 0.0
            Rt = self.waist_chain.fk([self._raw[n] for n in WAIST]).tip[:3, :3]
        else:
            Rt = np.eye(3)
        R_world_torso = Rp @ Rt
        to_torso = R_world_torso.T

        # --- optional hand landmarks (MediaPipe Hands), anatomical sides
        hand_pts = {}
        if cfg.use_hands and hands:
            for side, hl in hands.items():
                if hl is None:
                    continue
                H = L.mp_to_robot(np.asarray(hl, float).reshape(21, 3))
                if cfg.mirror:
                    H = H * np.array([1.0, -1.0, 1.0])
                    side = "right" if side == "left" else "left"
                if np.all(np.isfinite(H)):
                    hand_pts[side] = H

        # --- arms
        for side, (sh, el, wr, ix, pk) in L.ARM.items():
            key = f"{side}_arm"
            if not self._ok(vis, (sh, el, wr)):
                continue
            u, f = P[el] - P[sh], P[wr] - P[el]
            if np.linalg.norm(u) < 0.02 or np.linalg.norm(f) < 0.02:
                continue
            w = [cfg.w_upper, cfg.w_fore, cfg.w_hand, cfg.w_palm]
            h = n = None
            if side in hand_pts:
                H = hand_pts[side]
                h, n = self._hand_dir_normal(side, H[L.HAND_WRIST], H[5], H[17])
            elif self._ok(vis, (ix, pk)):
                h, n = self._hand_dir_normal(side, P[wr], P[ix], P[pk])
            if h is None:
                h, n = _unit(f), np.zeros(3)
                w[2], w[3] = 0.3 * w[2], 0.0
            tgt = {"upper": to_torso @ _unit(u), "fore": to_torso @ _unit(f),
                   "hand": to_torso @ h, "palm": to_torso @ n}
            q, err = self.arms[side].solve(tgt, w, self._q_arm[side])
            self._q_arm[side] = q
            for name, v in zip(self.arms[side].names, q):
                self._raw[name] = float(v)
            valid[key] = True
            errors[side] = err

        # --- head
        if self.has_neck and cfg.use_head:
            Rh = self._head_frame(P, vis)
            if Rh is not None:
                R = (R_world_torso @ self._R_head_base).T @ Rh  # = Ry(pitch) Rz(yaw)
                yaw = np.arctan2(R[1, 0], R[1, 1])
                pitch = np.arctan2(R[0, 2], R[2, 2]) - cfg.head_pitch_offset
                self._raw["neck_yaw_joint"] = self._clip("neck_yaw_joint", yaw)
                self._raw["neck_pitch_joint"] = self._clip("neck_pitch_joint", pitch)
                valid["head"] = True

        # --- finger curls
        for side, H in hand_pts.items():
            curls[side] = self._finger_curls(side, H)

        # --- smoothing + final clip
        q = np.array([self._raw[n] for n in self.out_names])
        if cfg.smoothing:
            q = self._filter(q, t)
        q = np.clip(q, self._lo, self._hi)
        return RetargetResult(dict(zip(self.out_names, map(float, q))), valid, errors, curls)

    # ------------------------------------------------------------------ hands
    @staticmethod
    def _hand_dir_normal(side, wrist, index, pinky):
        h = _unit(0.5 * (index + pinky) - wrist)
        if h is None:
            return None, None
        a, b = index - wrist, pinky - wrist
        n = np.cross(b, a) if side == "left" else np.cross(a, b)
        n = n - np.dot(n, h) * h
        n = _unit(n)
        if n is None:
            return None, None
        return h, n

    @staticmethod
    def _finger_curls(side, H):
        out = {}
        base_h = _unit(0.5 * (H[5] + H[17]) - H[0])
        for name, (mcp, pip, dip, tip) in L.HAND_FINGERS.items():
            ref = _unit(H[mcp] - H[0]) if name == "thumb" else base_h
            segs = [_unit(H[pip] - H[mcp]), _unit(H[dip] - H[pip]), _unit(H[tip] - H[dip])]
            if ref is None or any(s is None for s in segs):
                continue
            chain = [ref] + segs
            bends = [np.arccos(np.clip(np.dot(a, b), -1, 1)) for a, b in zip(chain, chain[1:])]
            full = (np.pi / 2) * (0.6 if name == "thumb" else 1.0)
            out[name] = float(np.clip(np.mean(bends) / full, 0.0, 1.0))
        return out


def solve_arm_directions(rt: "Retargeter", side: str, upper, fore, hand=None, palm=None, q_prev=None) -> dict:
    """Public helper (used by the text-to-motion stub): joint angles for one arm from unit direction targets
    in the torso frame (x forward, y left, z up). hand/palm optional (palm = out of the palm)."""
    w = [rt.cfg.w_upper, rt.cfg.w_fore, rt.cfg.w_hand, rt.cfg.w_palm]
    f = _unit(np.asarray(fore, float))
    h = _unit(np.asarray(hand, float)) if hand is not None else f
    if palm is None:
        n, w[3] = np.zeros(3), 0.0
    else:
        p = np.asarray(palm, float)
        n = _unit(p - np.dot(p, h) * h)
    tgt = {"upper": _unit(np.asarray(upper, float)), "fore": f, "hand": h, "palm": n}
    arm = rt.arms[side]
    q, _ = arm.solve(tgt, w, None if q_prev is None else np.array([q_prev[k] for k in arm.names]))
    return dict(zip(arm.names, map(float, q)))
