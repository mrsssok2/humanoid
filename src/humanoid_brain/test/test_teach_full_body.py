"""Held-out tests (committed before the code): teach mode for the FULL-BODY emulator (flag teach_mode; KINEMATIC).

Spec:
  humanoid_safety.full_body_clip: BASE_CHANNELS = (base_x, base_y, base_z, base_roll, base_yaw); FULL_BODY_JOINTS =
    UPPER_BODY_JOINTS + LEG_JOINTS + BASE_CHANNELS. check_full_body(clip, stand_z=0.81) -> Verdict(ok, rule, reason):
    upper body through SafetyFilter.check (limits / speed / self-collision); legs within the URDF limits tightened by
    safety.yaml legs.joint_limit_overrides and under legs.velocity_caps; base: z within stand_z + full_body.z_range_m,
    |roll| <= max_roll, |yaw| <= max_yaw, xy / z / angular speed under the full_body caps. The reason names the channel.
  humanoid_brain.motion.teach.process_recording(clip, still_rad_s, still_m_s, smooth_s) -> Clip: still frames at the
    start and end trimmed (a frame is still when every joint moves slower than still_rad_s and the base slower than
    still_m_s), zero-phase smoothing over smooth_s, times restart at 0, base_x / base_y relative to the first kept
    frame; meta {"trimmed_s": [start, end]}. Too little motion -> ValueError.
  Agent (MockRobot): "record a move called <name>" starts recording (teach mode); the camera stream (full body) is
    recorded; "done" processes + checks + saves ("Saved '<name>' (X.X s ...)") or refuses with the reason and saves
    nothing ("I won't save '<name>': ..."); "play <name>" runs it through the safety filter (all channels in the
    executed trajectory); "list moves"; "rename <a> to <b>"; "delete <name>". Replies only claim what happened.
"""
from __future__ import annotations

import numpy as np
import pytest

from humanoid_brain.agent import build_agent
from humanoid_brain.motion import Clip
from humanoid_brain.motion.teach import process_recording
from humanoid_common.joints import LEG_JOINTS
from humanoid_safety.full_body_clip import BASE_CHANNELS, FULL_BODY_JOINTS, check_full_body
from humanoid_safety.trajectory_filter import UPPER_BODY_JOINTS

ALL_ON = {"command_mode": True, "teach_mode": True, "voice_editing": True, "camera_mode": True}
Z0 = 0.81
FPS = 30.0


def frame(k, kick=1.0, knee=1.2):
    """Operator demo: still 1 s, a left-knee kick with a waist twist and a 0.1 m side step over 2 s, still 1 s."""
    s = 0.0 if k < 30 or k >= 90 else np.sin(np.pi * (k - 30) / 60)
    q = dict.fromkeys(FULL_BODY_JOINTS, 0.0)
    q.update({"right_shoulder_roll_joint": -0.3, "left_shoulder_roll_joint": 0.3, "base_z": Z0,
              "left_hip_pitch_joint": -0.9 * s * kick, "left_knee_joint": knee * s * kick,
              "waist_yaw_joint": 0.3 * s, "base_y": 0.1 * min(1.0, max(0.0, (k - 30) / 60))})
    return q


def demo_clip(n=120, **kw):
    t = np.arange(n) / FPS
    return Clip(list(FULL_BODY_JOINTS), t, np.array([[frame(k, **kw)[j] for j in FULL_BODY_JOINTS] for k in range(n)]))


# ---------------------------------------------------------------- processing
def test_trim_still_start_and_end():
    c = process_recording(demo_clip(), still_rad_s=0.05, still_m_s=0.02, smooth_s=0.1)
    a, b = c.meta["trimmed_s"]
    assert 0.8 <= a <= 1.05 and 0.8 <= b <= 1.05
    assert 1.9 <= c.duration <= 2.3 and c.times[0] == 0.0


def test_base_xy_relative_and_smoothed():
    raw = demo_clip()
    rng = np.random.default_rng(0)
    raw = raw.replace(positions=raw.positions + rng.normal(0, 0.01, raw.positions.shape) * (np.arange(len(FULL_BODY_JOINTS)) < 31))
    c = process_recording(raw, still_rad_s=0.05, still_m_s=0.02, smooth_s=0.1)
    i = c.index("base_y")
    assert abs(c.positions[0, i]) < 1e-9 and c.positions[-1, i] == pytest.approx(0.1, abs=0.01)
    k = c.index("left_knee_joint")
    assert np.std(np.diff(c.positions[:, k], 2)) < np.std(np.diff(raw.positions[:, raw.index("left_knee_joint")], 2)) / 2


def test_no_motion_raises():
    t = np.arange(60) / FPS
    still = Clip(list(FULL_BODY_JOINTS), t, np.array([[frame(0)[j] for j in FULL_BODY_JOINTS]] * 60))
    with pytest.raises(ValueError):
        process_recording(still, still_rad_s=0.05, still_m_s=0.02, smooth_s=0.1)


# ---------------------------------------------------------------- full-body check
def test_safe_demo_passes():
    c = process_recording(demo_clip(), still_rad_s=0.05, still_m_s=0.02, smooth_s=0.1)
    v = check_full_body(c, stand_z=Z0)
    assert v.ok, v.reason


def test_knee_beyond_safety_limit_refused_with_reason():
    c = process_recording(demo_clip(knee=2.6), still_rad_s=0.05, still_m_s=0.02, smooth_s=0.1)
    v = check_full_body(c, stand_z=Z0)
    assert not v.ok and "left_knee_joint" in v.reason


@pytest.mark.parametrize("ch,val", [("base_z", Z0 + 1.0), ("base_roll", 0.8), ("base_yaw", 2.0)])
def test_base_out_of_range_refused(ch, val):
    c = demo_clip()
    q = c.positions.copy()
    q[60:, c.index(ch)] = val
    v = check_full_body(c.replace(positions=q), stand_z=Z0)
    assert not v.ok and ch in v.reason


def test_too_fast_leg_refused():
    c = demo_clip()
    q = c.positions.copy()
    q[60, c.index("right_knee_joint")] = 1.0                       # 1 rad in one 33 ms frame = 30 rad/s
    v = check_full_body(c.replace(positions=q), stand_z=Z0)
    assert not v.ok and "right_knee_joint" in v.reason


def test_channel_list():
    assert FULL_BODY_JOINTS == tuple(UPPER_BODY_JOINTS) + tuple(LEG_JOINTS) + BASE_CHANNELS
    assert BASE_CHANNELS == ("base_x", "base_y", "base_z", "base_roll", "base_yaw")


# ---------------------------------------------------------------- agent flow on the mock robot
@pytest.fixture
def agent():
    return build_agent(flags=ALL_ON)


def record(agent, name, **kw):
    r = agent.say(f"record a move called {name}")
    assert r.outcome == "done" and agent.robot.mode == "teach", r.reply
    for k in range(120):
        agent.robot.feed_camera(k / FPS, frame(k, **kw))
    return agent.say("done")


def test_record_play_list_rename_delete(agent):
    r = record(agent, "kick")
    assert r.outcome == "done" and r.reply.startswith("Saved 'kick'"), r.reply
    clip = agent.library.load("kick")
    assert set(FULL_BODY_JOINTS) <= set(clip.joint_names) and 1.9 <= clip.duration <= 2.3
    r = agent.say("play kick")
    assert r.outcome == "done", r.reply
    traj = agent.robot.executed[-1]["trajectory"]
    assert np.ptp(traj.positions[:, traj.index("left_knee_joint")]) > 0.8
    assert np.ptp(traj.positions[:, traj.index("base_y")]) > 0.05
    r = agent.say("list moves")
    assert r.outcome == "info" and "'kick'" in r.reply
    r = agent.say("rename kick to big kick")
    assert r.outcome == "done" and [i.name for i in agent.library.list()] == ["big kick"], r.reply
    r = agent.say("delete big kick")
    assert r.outcome == "done" and agent.library.list() == []


def test_unsafe_recording_refused_nothing_saved(agent):
    r = record(agent, "deep kick", knee=2.6)
    assert r.outcome == "refused" and r.reply.startswith("I won't save 'deep kick'") and "knee" in r.reply, r.reply
    assert agent.library.list() == []


def test_rename_missing_and_onto_existing_honest(agent):
    record(agent, "kick")
    record(agent, "hop")
    r = agent.say("rename kick to hop")
    assert r.outcome == "clarify" and sorted(i.name for i in agent.library.list()) == ["hop", "kick"]
    r = agent.say("rename nothing to something")
    assert r.outcome == "clarify"


def test_stop_while_recording_saves_nothing(agent):
    agent.say("record a move called oops")
    for k in range(60):
        agent.robot.feed_camera(k / FPS, frame(k))
    r = agent.say("stop")
    assert r.outcome == "stopped" and agent.library.list() == []


def test_too_fast_demo_is_slowed_not_refused(agent):
    """Held-out (before the fix): mock teach check 2026-11-28 22:00 - a normal synthetic step was refused ('right knee
    moves at 6.7 rad/s, over its cap 6.0'). Spec: a clip that breaks ONLY speed caps is slowed down on save (times
    stretched by the needed factor + 5 %) until check_full_body passes, and the reply says so ('slowed to N %');
    position limits / self-collision still refuse."""
    r = agent.say("record a move called quick kick")
    assert r.outcome == "done"
    for k in range(120):
        q = frame(k)
        if 60 <= k < 64:                                              # right knee 0.25 rad per 33 ms frame = 7.5 rad/s
            q["right_knee_joint"] = 0.25 * (k - 59)
        elif 64 <= k < 68:
            q["right_knee_joint"] = 0.25 * (68 - k)
        agent.robot.feed_camera(k / FPS, q)
    r = agent.say("done")
    assert r.outcome == "done" and "slowed to" in r.reply, r.reply
    assert check_full_body(agent.library.load("quick kick"), stand_z=Z0).ok


def test_low_pass_tail_is_trimmed():
    """Held-out (before the fix) for INC-0035: the trailing knee's low-pass tail (tau 0.12 s, still 0.057 rad/s 0.4 s
    after the demo) kept 0.4 s of 'motion'. Spec: process_recording judges stillness of the leg channels on the
    UNFILTERED signal, reconstructed by inverting the teleop leg low-pass (x + tau dx/dt, tau from legs.yaml), so an
    exponential settle is trimmed: the clip is within 0.15 s of the real motion."""
    c = demo_clip()
    q = c.positions.copy()
    k = c.index("right_knee_joint")
    t = c.times
    # right knee: real motion 1.0 .. 3.0 s, then an exponential settle (tau 0.12) from 2 rad/s like the leg filter
    motion = (t >= 1.0) & (t < 3.0)
    q[motion, k] = 0.6 * np.sin(np.pi * (t[motion] - 1.0) / 2.0) ** 2
    tail = t >= 3.0
    q[tail, k] = -2.0 * 0.12 * (1 - np.exp(-(t[tail] - 3.0) / 0.12)) * 0 + 0.24 * np.exp(-(t[tail] - 3.0) / 0.12)
    clip = process_recording(c.replace(positions=q), still_rad_s=0.05, still_m_s=0.02, smooth_s=0.1)
    assert clip.duration == pytest.approx(2.0, abs=0.15), (clip.duration, clip.meta)


def test_ros_backend_records_raw_legs_when_available():
    """Held-out (before the fix): mock teach run 6 - inverting the leg low-pass on the recorded TARGETS amplifies
    timestamp jitter (clip 2.9 s). Spec: teleop also publishes the pre-filter leg angles (/humanoid/legs/raw); RosRobot
    .on_legs(joints, raw=True) marks raw_legs and from then on ignores the filtered targets; teach save then trims
    without inverting (leg_tau_s=0)."""
    from pathlib import Path
    from humanoid_brain.agent.ros_backend import RosRobot
    r = RosRobot(lambda *a: None, lambda: None, lambda m: None)
    r.on_legs({"left_knee_joint": 1.0}, raw=True)
    r.on_legs({"left_knee_joint": 0.7})                            # filtered target arrives later: ignored
    assert r.raw_legs is True and r.body["left_knee_joint"] == 1.0
    root = Path(__file__).resolve().parents[2]
    assert '"/humanoid/legs/raw"' in (root / "humanoid_teleop/humanoid_teleop/teleop_node.py").read_text()
    assert '"/humanoid/legs/raw"' in (root / "humanoid_brain/humanoid_brain/brain_node.py").read_text()


def test_ros_backend_records_user_side_base_when_available():
    """Held-out (before the fix), INC-0035 notes (b): the recorded base came robot-side (/humanoid/base/pose_cmd, from
    the MEASURED legs) and trailed the operator by ~0.29 s. Spec: teleop publishes its own foot-lock pose from the RAW
    legs on /humanoid/base/raw; RosRobot.on_base_pose(..., raw=True) marks raw_base and then ignores pose_cmd;
    brain_node subscribes it. Playback is unchanged (through the safety node's BasePoseGate)."""
    from pathlib import Path
    from humanoid_brain.agent.ros_backend import RosRobot
    r = RosRobot(lambda *a: None, lambda: None, lambda m: None)
    r.on_base_pose(0.1, 0.2, 0.8, 0.0, 0.0, raw=True)
    r.on_base_pose(9.0, 9.0, 0.8, 0.0, 0.0)                        # robot-side pose arrives later: ignored
    assert r.raw_base is True and (r.body["base_x"], r.body["base_y"]) == (0.1, 0.2)
    root = Path(__file__).resolve().parents[2]
    assert '"/humanoid/base/raw"' in (root / "humanoid_teleop/humanoid_teleop/teleop_node.py").read_text()
    assert '"/humanoid/base/raw"' in (root / "humanoid_brain/humanoid_brain/brain_node.py").read_text()
