"""Held-out tests (committed before the code): live walking intent from the operator's hips (flag camera_walk_kinematic).

KINEMATIC MVP: the result drives a base pose that is set directly (no balance, no stepping legs).

Why an image anchor: MediaPipe Pose *world* landmarks have their origin between the hips, so hip displacement is
invisible in them. The sender adds an image-space anchor (HMN1 FLAG_ANCHOR, 4 x f32):
  protocol.image_anchor(landmarks (33, >=2) normalised [0..1], visibility (33,), width, height) -> (4,) | None
      hip_x, hip_y : midpoint of the hips (23, 24) in image-HEIGHT units (x * W / H, y)
      torso_len    : |shoulder midpoint - hip midpoint| in image-height units (grows as the operator comes closer)
      visibility   : min visibility of the 4 landmarks used;  None if any is missing / non-finite.
Spec (humanoid_teleop.walk, pure Python):
  load_walk_config(path=None) -> WalkConfig  (src/humanoid_teleop/config/walk.yaml; fails closed on bad values)
  hip_yaw_from_world(pose_world_mp (33, 3)) -> rad, + = operator turned to THEIR left (CCW seen from above)
  WalkObservation(hip_x, hip_y, torso_len, visibility, hip_yaw=None)
  WalkIntent(cfg): update(t, obs | None) -> WalkCommand(u=(ux, uy, uw), state); tick(t); stop(); resume(); recalibrate()
    * u is a FRACTION of the safety max speed, each axis in [-1, 1] (the m/s numbers live only in safety.yaml);
      ux forward (operator steps toward the camera = their forward), uy left (operator steps to THEIR left = image
      right, robot goes to ITS left; no left/right swap), uw CCW.
    * displacement vs the calibrated neutral: lateral (hip_x - x0) / torso_len0, forward torso_len / torso_len0 - 1,
      yaw hip_yaw - yaw0. Per axis: |d| <= deadband -> 0 exactly; beyond: (|d| - deadband) / (full_scale - deadband),
      saturated at 1, sign kept; then a first-order low-pass (tau_s) on the sample time.
    * calibration: state "calibrating" (u = 0) until cfg.calib_s of valid frames whose lateral / forward spread stays
      <= cfg.calib_max_spread; moving restarts it. Neutral = median. Then "active". recalibrate() starts over.
    * pose lost: obs None or visibility < cfg.min_visibility -> u = 0 in THAT call, state "lost"; tick(t) with no
      valid frame for > cfg.lost_timeout_s -> u = 0, "lost". On re-acquire the filter restarts from 0 (no jump).
    * stop(): u = 0 at once and on every later call ("stopped") until resume(); resume() restarts from 0.
"""
from __future__ import annotations

import numpy as np
import pytest
import yaml

import synthetic_poses as sp
from humanoid_common.flags import DEFAULT_PATH, load_flags
from humanoid_teleop.bridge import protocol as P
from humanoid_teleop.walk import (WalkConfig, WalkIntent, WalkObservation, hip_yaw_from_world, load_walk_config)

FPS = 30.0
X0, Y0, T0 = 0.889, 0.62, 0.30         # neutral: centre of a 16:9 image (W/H = 1.778), torso 0.30 image heights


def obs(dx=0.0, scale=1.0, yaw=None, vis=0.99):
    """dx in torso lengths (+ = operator's left = image right)."""
    return WalkObservation(X0 + dx * T0, Y0, T0 * scale, vis, yaw)


def feed(w, frames, t0=0.0):
    out, t = None, t0
    for o in frames:
        out = w.update(t, o)
        t += 1 / FPS
    return out, t


def calibrated(cfg=None):
    cfg = cfg or load_walk_config()
    w = WalkIntent(cfg)
    out, t = feed(w, [obs(yaw=0.0)] * int((cfg.calib_s + 0.5) * FPS))
    assert out.state == "active"
    return w, t, cfg


def settle(w, o, t, secs=2.0):
    return feed(w, [o] * int(secs * FPS), t)


# ---------------------------------------------------------------- config / flags
def test_config_file_and_flag():
    cfg = load_walk_config()
    assert isinstance(cfg, WalkConfig)
    for ax in ("lat", "fwd", "yaw"):
        assert 0 < getattr(cfg, f"deadband_{ax}") < getattr(cfg, f"full_scale_{ax}")
    assert cfg.tau_s > 0 and cfg.calib_s > 0 and cfg.lost_timeout_s > 0 and 0 < cfg.min_visibility < 1
    assert load_flags(DEFAULT_PATH).get("camera_walk_kinematic") is False


def test_bad_config_rejected(tmp_path):
    from humanoid_teleop.walk import DEFAULT_WALK_CONFIG
    d = yaml.safe_load(open(DEFAULT_WALK_CONFIG))
    d["deadband_lat"] = d["full_scale_lat"] * 2
    p = tmp_path / "w.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        load_walk_config(p)
    d = yaml.safe_load(open(DEFAULT_WALK_CONFIG))
    d["tau_s"] = float("nan")
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        load_walk_config(p)


# ---------------------------------------------------------------- image anchor + protocol
def _landmarks(hip_x=0.5, hip_y=0.6, torso=0.3):
    lm = np.full((33, 3), 0.5)
    lm[23, :2], lm[24, :2] = (hip_x + 0.05, hip_y), (hip_x - 0.05, hip_y)
    lm[11, :2], lm[12, :2] = (hip_x + 0.08, hip_y - torso), (hip_x - 0.08, hip_y - torso)
    return lm


def test_image_anchor_units():
    a = P.image_anchor(_landmarks(0.5, 0.6, 0.3), np.ones(33), 1280, 720)
    assert a[0] == pytest.approx(0.5 * 1280 / 720) and a[1] == pytest.approx(0.6)
    assert a[2] == pytest.approx(0.3) and a[3] == pytest.approx(1.0)
    b = P.image_anchor(_landmarks(0.6, 0.6, 0.3), np.ones(33), 1280, 720)
    assert b[0] - a[0] == pytest.approx(0.1 * 1280 / 720)


def test_image_anchor_missing():
    vis = np.ones(33)
    vis[23] = 0.2
    assert P.image_anchor(_landmarks(), vis, 1280, 720)[3] == pytest.approx(0.2)
    lm = _landmarks()
    lm[24, 0] = np.nan
    assert P.image_anchor(lm, np.ones(33), 1280, 720) is None
    assert P.image_anchor(None, None, 1280, 720) is None


def test_anchor_roundtrip_and_size():
    f = P.LandmarkFrame(session=1, seq=2, t_capture=1.0, t_send=1.01, pose_world=sp.make_pose(), pose_visibility=np.ones(33),
                        hands={"left": sp.make_hand("left"), "right": sp.make_hand("right")},
                        anchor=np.array([0.9, 0.6, 0.3, 0.95]))
    b = P.encode(f)
    assert len(b) <= P.MAX_DATAGRAM
    g = P.decode(b)
    assert np.allclose(g.anchor, [0.9, 0.6, 0.3, 0.95], atol=1e-6)
    f.anchor = None
    assert P.decode(P.encode(f)).anchor is None


# ---------------------------------------------------------------- hip yaw from world landmarks
def test_hip_yaw_sign():
    assert hip_yaw_from_world(sp.make_pose()) == pytest.approx(0.0, abs=1e-6)
    for yaw in (0.3, -0.4):
        assert hip_yaw_from_world(sp.make_pose(pelvis_yaw=yaw)) == pytest.approx(yaw, abs=0.02)


# ---------------------------------------------------------------- calibration
def test_zero_while_calibrating_then_active():
    cfg = load_walk_config()
    w = WalkIntent(cfg)
    out, _ = feed(w, [obs(dx=0.5)] * int(cfg.calib_s * FPS * 0.5))
    assert out.state == "calibrating" and out.u == (0.0, 0.0, 0.0)


def test_moving_during_calibration_does_not_calibrate():
    cfg = load_walk_config()
    w = WalkIntent(cfg)
    frames = [obs(dx=0.3 * np.sin(k / 3)) for k in range(int(3 * cfg.calib_s * FPS))]
    out, _ = feed(w, frames)
    assert out.state == "calibrating" and out.u == (0.0, 0.0, 0.0)


def test_neutral_with_noise_is_exactly_zero():
    w, t, cfg = calibrated()
    rng = np.random.default_rng(0)
    frames = [obs(dx=rng.uniform(-0.6, 0.6) * cfg.deadband_lat, scale=1 + rng.uniform(-0.6, 0.6) * cfg.deadband_fwd,
                  yaw=rng.uniform(-0.6, 0.6) * cfg.deadband_yaw) for _ in range(90)]
    for o in frames:
        out = w.update(t, o)
        t += 1 / FPS
        assert out.u == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------- directions (no left/right swap)
def test_step_to_operators_left_moves_robot_left():
    w, t, cfg = calibrated()
    out, _ = settle(w, obs(dx=cfg.full_scale_lat), t)
    ux, uy, uw = out.u
    assert uy > 0.9 and abs(ux) < 1e-9 and abs(uw) < 1e-9


def test_step_to_operators_right_moves_robot_right():
    w, t, cfg = calibrated()
    out, _ = settle(w, obs(dx=-cfg.full_scale_lat), t)
    assert out.u[1] < -0.9


def test_step_forward_and_back():
    w, t, cfg = calibrated()
    out, t = settle(w, obs(scale=1 + cfg.full_scale_fwd), t)
    assert out.u[0] > 0.9 and abs(out.u[1]) < 1e-9
    out, _ = settle(w, obs(scale=1 - cfg.full_scale_fwd), t, 3.0)
    assert out.u[0] < -0.9


def test_turn_left_turns_robot_left():
    w, t, cfg = calibrated()
    out, _ = settle(w, obs(yaw=cfg.full_scale_yaw), t)
    assert out.u[2] > 0.9


def test_deadband_edge_is_continuous_and_saturates():
    w, t, cfg = calibrated()
    out, t = settle(w, obs(dx=cfg.deadband_lat * 1.05), t)
    assert 0 < out.u[1] < 0.1
    out, _ = settle(w, obs(dx=cfg.full_scale_lat * 5), t)
    assert out.u[1] == pytest.approx(1.0, abs=1e-6) and all(abs(u) <= 1.0 for u in out.u)


def test_smoothing_step_response():
    w, t, cfg = calibrated()
    first = w.update(t, obs(dx=cfg.full_scale_lat * 2))
    assert 0 <= first.u[1] < 0.5
    out, _ = feed(w, [obs(dx=cfg.full_scale_lat * 2)] * int(4 * cfg.tau_s * FPS), t + 1 / FPS)
    assert out.u[1] > 0.95


# ---------------------------------------------------------------- pose lost / stop
def test_pose_lost_zero_in_the_same_call():
    w, t, cfg = calibrated()
    _, t = settle(w, obs(dx=cfg.full_scale_lat), t)
    out = w.update(t, None)
    assert out.u == (0.0, 0.0, 0.0) and out.state == "lost"
    out = w.update(t + 0.01, obs(dx=cfg.full_scale_lat, vis=cfg.min_visibility * 0.5))
    assert out.u == (0.0, 0.0, 0.0) and out.state == "lost"


def test_no_frames_timeout_zero():
    w, t, cfg = calibrated()
    _, t = settle(w, obs(dx=cfg.full_scale_lat), t)
    assert w.tick(t + cfg.lost_timeout_s * 0.5).u[1] > 0.5
    out = w.tick(t + cfg.lost_timeout_s * 1.5)
    assert out.u == (0.0, 0.0, 0.0) and out.state == "lost"


def test_reacquire_restarts_from_zero():
    w, t, cfg = calibrated()
    _, t = settle(w, obs(dx=cfg.full_scale_lat), t)
    w.update(t, None)
    out = w.update(t + 0.5, obs(dx=cfg.full_scale_lat))
    assert out.state == "active" and out.u[1] < 0.5


def test_stop_latches_until_resume():
    w, t, cfg = calibrated()
    _, t = settle(w, obs(dx=cfg.full_scale_lat), t)
    w.stop()
    out, t = settle(w, obs(dx=cfg.full_scale_lat * 3), t)
    assert out.u == (0.0, 0.0, 0.0) and out.state == "stopped"
    assert w.tick(t).u == (0.0, 0.0, 0.0)
    w.resume()
    out = w.update(t, obs(dx=cfg.full_scale_lat))
    assert out.state == "active" and out.u[1] < 0.5


def test_recalibrate_uses_new_neutral():
    w, t, cfg = calibrated()
    w.recalibrate()
    out, t = feed(w, [obs(dx=1.0, yaw=0.0)] * int((cfg.calib_s + 0.5) * FPS), t)
    assert out.state == "active" and out.u == (0.0, 0.0, 0.0)          # standing still at the new spot
    out, _ = settle(w, obs(dx=1.0 + cfg.full_scale_lat), t)
    assert out.u[1] > 0.9
