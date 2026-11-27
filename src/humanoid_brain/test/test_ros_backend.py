"""Held-out tests (before implementation): the ROS robot backend keeps the no-false-claims rule over ROS.

RosRobot(publish_traj, publish_stop, publish_mode, confirm_timeout_s) mirrors MockRobot's interface for the agent.
  execute() publishes (task_id, trajectory) and returns at once; run_until_idle() waits for a safety-node event
  {"id", "status": done|aborted|rejected|cancelled, "reason"}; no event within the timeout -> the task FAILS with
  reason "no confirmation" (never assumed done). set_mode() publishes a request; robot.mode changes only when
  on_mode() confirms it. stop() publishes stop and cancels the running task.
"""
import threading

import pytest

from humanoid_brain.agent import build_agent
from humanoid_brain.agent.ros_backend import RosRobot

ON = {"command_mode": True, "teach_mode": True, "voice_editing": True, "camera_mode": True}


def make(responder=None, mode_responder=None, timeout=0.3):
    sent = {"traj": [], "stop": 0, "mode": []}
    robot = None

    def pub_traj(task_id, traj):
        sent["traj"].append((task_id, traj))
        if responder:
            responder(robot, task_id, traj)

    def pub_stop():
        sent["stop"] += 1

    def pub_mode(m):
        sent["mode"].append(m)
        if mode_responder:
            mode_responder(robot, m)

    robot = RosRobot(pub_traj, pub_stop, pub_mode, confirm_timeout_s=timeout)
    return robot, sent


def done_later(robot, task_id, traj):
    threading.Timer(0.05, lambda: robot.on_event({"id": task_id, "status": "done", "reason": ""})).start()


def test_confirmed_motion_is_claimed():
    robot, sent = make(done_later, lambda r, m: r.on_mode(m))
    a = build_agent(flags=ON, robot=robot)
    r = a.say("wave")
    assert r.outcome == "done" and r.claims == ["wave"] and len(sent["traj"]) == 1


def test_no_confirmation_is_a_failure_not_a_claim():
    robot, _ = make(None, lambda r, m: r.on_mode(m), timeout=0.2)
    a = build_agent(flags=ON, robot=robot)
    r = a.say("wave")
    assert r.outcome == "failed" and r.claims == [] and "waved" not in r.reply.lower()
    assert "confirm" in r.reply.lower()


@pytest.mark.parametrize("status,reason", [("rejected", "self_collision"), ("aborted", "tracking error")])
def test_safety_node_rejection_is_reported(status, reason):
    def resp(robot, task_id, traj):
        robot.on_event({"id": task_id, "status": status, "reason": reason})
    robot, _ = make(resp, lambda r, m: r.on_mode(m))
    r = build_agent(flags=ON, robot=robot).say("take a bow")
    assert r.outcome == "failed" and r.claims == [] and reason.replace("_", " ").split()[0] in r.reply.replace("_", " ")


def test_mode_needs_confirmation():
    robot, sent = make(None, None, timeout=0.2)          # mode manager never answers
    a = build_agent(flags=ON, robot=robot)
    r = a.say("camera mode")
    assert sent["mode"] == ["camera"] and robot.mode != "camera"
    assert r.outcome == "failed" and "camera mode." not in r.reply.lower()


def test_stop_publishes_and_cancels():
    robot, sent = make(None, lambda r, m: r.on_mode(m), timeout=5.0)
    a = build_agent(flags=ON, robot=robot)
    a.say("dance", wait=False)
    assert robot.running
    r = a.say("stop")
    assert r.outcome == "stopped" and sent["stop"] == 1 and not robot.running
    assert robot.executed[-1]["status"] == "cancelled"


def test_teach_recording_from_camera_joints():
    robot, _ = make(None, lambda r, m: r.on_mode(m))
    a = build_agent(flags=ON, robot=robot)
    a.say("learn this move and call it salute")
    for k in range(40):
        robot.on_camera_joints(k / 30, {"right_shoulder_roll_joint": -0.5 - 0.2 * (k / 40)})
    assert a.say("done").outcome == "done" and "salute" in [i.name for i in a.library.list()]
