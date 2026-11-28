"""Landmark datagram codec (v1). One UDP datagram per camera frame, little-endian.

    header  (36 B)  magic "HMN1" | version u8 | flags u8 | reserved u16 | session u32 | seq u32
                    | t_capture f64 | t_send f64 | track_ms f32
    pose    (528 B, if FLAG_POSE)        33 x (x, y, z, visibility) f32   MediaPipe *world* landmarks, metres
    left    (252 B, if FLAG_LEFT_HAND)   21 x (x, y, z) f32               subject's anatomical left hand
    right   (252 B, if FLAG_RIGHT_HAND)  21 x (x, y, z) f32
    anchor  (16 B,  if FLAG_ANCHOR)      hip_x, hip_y, torso_len, visibility f32  image-space body anchor (walking)

Hand coordinates are metric world landmarks if FLAG_HANDS_WORLD is set; otherwise they are image
landmarks scaled to pixels (x*W, y*H, z*W). Directions and curls are fine in that space, absolute
distances are not. The anchor (image_anchor()) exists because world landmarks have their origin between the hips,
so they cannot show the operator stepping sideways / toward the camera. Max size 1084 B, below the 1472 B UDP payload of a 1500 MTU, so no IP fragmentation.
Timestamps are sender wall-clock seconds (time.time()); `t_capture` is when the camera frame was read.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"HMN1"
ACK_MAGIC = b"HMNA"
VERSION = 1
MAX_DATAGRAM = 1472

FLAG_POSE, FLAG_LEFT_HAND, FLAG_RIGHT_HAND, FLAG_MIRRORED, FLAG_HANDS_WORLD, FLAG_ANCHOR = 1, 2, 4, 8, 16, 32

_HDR = struct.Struct("<4sBBHIIddf")
_ACK = struct.Struct("<4sBxxxIIdd")
_POSE_N, _HAND_N, _ANCHOR_N = 33 * 4, 21 * 3, 4
_F32 = np.dtype("<f4")


class ProtocolError(ValueError):
    pass


@dataclass
class LandmarkFrame:
    session: int
    seq: int
    t_capture: float
    t_send: float
    track_ms: float = 0.0
    pose_world: np.ndarray | None = None          # (33, 3) MediaPipe world axes
    pose_visibility: np.ndarray | None = None     # (33,)
    hands: dict = field(default_factory=lambda: {"left": None, "right": None})   # side -> (21, 3) | None
    mirrored: bool = False                        # True if the image was flipped BEFORE inference
    hands_world: bool = False
    anchor: np.ndarray | None = None              # (4,) image_anchor(): hip_x, hip_y, torso_len, visibility


def _check_finite(name, a):
    if not np.all(np.isfinite(a)):
        raise ProtocolError(f"non-finite values in {name}")


def encode(f: LandmarkFrame) -> bytes:
    flags = 0
    parts = []
    if f.pose_world is not None:
        p = np.asarray(f.pose_world, float).reshape(33, 3)
        v = np.ones(33) if f.pose_visibility is None else np.asarray(f.pose_visibility, float).reshape(33)
        flags |= FLAG_POSE
        parts.append(np.column_stack([p, v]).astype(_F32).tobytes())
    for side, bit in (("left", FLAG_LEFT_HAND), ("right", FLAG_RIGHT_HAND)):
        h = (f.hands or {}).get(side)
        if h is not None:
            flags |= bit
            parts.append(np.asarray(h, float).reshape(21, 3).astype(_F32).tobytes())
    if f.anchor is not None:
        flags |= FLAG_ANCHOR
        parts.append(np.asarray(f.anchor, float).reshape(_ANCHOR_N).astype(_F32).tobytes())
    if f.mirrored:
        flags |= FLAG_MIRRORED
    if f.hands_world:
        flags |= FLAG_HANDS_WORLD
    hdr = _HDR.pack(MAGIC, VERSION, flags, 0, f.session & 0xFFFFFFFF, f.seq & 0xFFFFFFFF,
                    float(f.t_capture), float(f.t_send), float(f.track_ms))
    return hdr + b"".join(parts)


def decode(b: bytes) -> LandmarkFrame:
    if len(b) < _HDR.size:
        raise ProtocolError("datagram shorter than header")
    magic, ver, flags, _, session, seq, t_cap, t_send, track_ms = _HDR.unpack_from(b)
    if magic != MAGIC:
        raise ProtocolError("bad magic")
    if ver != VERSION:
        raise ProtocolError(f"unsupported version {ver}")
    expect = _HDR.size + 4 * ((_POSE_N if flags & FLAG_POSE else 0)
                              + (_HAND_N if flags & FLAG_LEFT_HAND else 0)
                              + (_HAND_N if flags & FLAG_RIGHT_HAND else 0)
                              + (_ANCHOR_N if flags & FLAG_ANCHOR else 0))
    if len(b) != expect:
        raise ProtocolError(f"length {len(b)} != expected {expect}")
    if not (np.isfinite(t_cap) and np.isfinite(t_send)):
        raise ProtocolError("non-finite timestamps")
    off = _HDR.size
    pose = vis = None
    if flags & FLAG_POSE:
        a = np.frombuffer(b, _F32, _POSE_N, off).astype(float).reshape(33, 4)
        off += 4 * _POSE_N
        _check_finite("pose", a)
        pose, vis = a[:, :3].copy(), a[:, 3].copy()
    hands = {"left": None, "right": None}
    for side, bit in (("left", FLAG_LEFT_HAND), ("right", FLAG_RIGHT_HAND)):
        if flags & bit:
            h = np.frombuffer(b, _F32, _HAND_N, off).astype(float).reshape(21, 3)
            off += 4 * _HAND_N
            _check_finite(f"{side} hand", h)
            hands[side] = h
    anchor = None
    if flags & FLAG_ANCHOR:
        anchor = np.frombuffer(b, _F32, _ANCHOR_N, off).astype(float).copy()
        off += 4 * _ANCHOR_N
        _check_finite("anchor", anchor)
    return LandmarkFrame(session, seq, t_cap, t_send, float(track_ms), pose, vis, hands,
                         bool(flags & FLAG_MIRRORED), bool(flags & FLAG_HANDS_WORLD), anchor)


def image_anchor(landmarks, visibility, width: int, height: int):
    """Body anchor from MediaPipe Pose IMAGE landmarks (normalised 0..1): (hip_x, hip_y, torso_len, visibility).

    hip_x, hip_y = midpoint of the hips (23, 24) in image-HEIGHT units (x * W / H, y); torso_len = |shoulder midpoint
    (11, 12) - hip midpoint| in the same units (grows as the operator comes closer); visibility = min of the four.
    None if landmarks are missing or non-finite. Non-mirrored camera: image right = the subject's left.
    """
    if landmarks is None or visibility is None or not height:
        return None
    lm = np.asarray(landmarks, float)
    vis = np.asarray(visibility, float)
    if lm.ndim != 2 or lm.shape[0] < 33 or lm.shape[1] < 2 or vis.shape[0] < 33:
        return None
    sx = width / height
    pts = lm[[11, 12, 23, 24], :2] * [sx, 1.0]
    v = vis[[11, 12, 23, 24]]
    if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(v))):
        return None
    hip, sh = pts[2:].mean(axis=0), pts[:2].mean(axis=0)
    return np.array([hip[0], hip[1], float(np.linalg.norm(sh - hip)), float(v.min())])


def encode_ack(session: int, seq: int, t_send: float, t_recv: float) -> bytes:
    """Receiver -> sender echo, for round-trip time and clock-offset estimates on the sender."""
    return _ACK.pack(ACK_MAGIC, VERSION, session & 0xFFFFFFFF, seq & 0xFFFFFFFF, t_send, t_recv)


def decode_ack(b: bytes):
    if len(b) != _ACK.size:
        raise ProtocolError("bad ack length")
    magic, ver, session, seq, t_send, t_recv = _ACK.unpack(b)
    if magic != ACK_MAGIC or ver != VERSION:
        raise ProtocolError("bad ack")
    return session, seq, t_send, t_recv
