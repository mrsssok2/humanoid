"""Held-out tests (committed before the code): one intent grammar for every mode, through a MOCK LLM (FakeLLM).

Real Ollama run tomorrow under the GPU lock; here the model's raw output is scripted.
Spec:
  * humanoid_brain.agent.tools.intent_schema() -> JSON schema for constrained decoding (Ollama `format`):
    {"oneOf": [{plan: {"calls": [<= 4 items, each oneOf one tool: {"tool": {"const": name}, "args": <that tool's
    parameters>}]}}, {"reply": string}]}. Every tool in TOOLS has exactly one call variant with its own args schema.
  * New tool walk_mode {"on": boolean}: flag-gated (camera_walk_kinematic or camera_full_body); the robot confirms
    (MockRobot.walk_enabled; RosRobot waits for the safety node's latched /humanoid/walk/enabled); reply "Walking on."
    / "Walking off." only after confirmation, honest refusal when the flags are off. Router: "walk mode on|off",
    "enable|disable walking", "walking on|off".
  * Intents across modes through the LLM: copy me (camera), record / play / list / rename / delete, wave / dance,
    walk mode on / off.
  * Stop always wins: any utterance with stop never reaches the LLM and stops at once.
  * Honest failures: no JSON, unknown tool, bad args, > 4 calls, out-of-bounds speed -> nothing executed, reply says
    the plan failed checks / asks; LLM down -> the rule router still serves.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from humanoid_brain.agent import build_agent
from humanoid_brain.agent.llm import FakeLLM
from humanoid_brain.agent.tools import TOOLS, check_schema, intent_schema

ALL_ON = {"command_mode": True, "teach_mode": True, "voice_editing": True, "camera_mode": True,
          "camera_walk_kinematic": True, "camera_full_body": True}


def J(*calls):
    return json.dumps({"calls": [{"tool": t, "args": a} for t, a in calls]})


def agent_with(script, flags=ALL_ON):
    llm = FakeLLM(script)
    return build_agent(llm=llm, flags=flags), llm


# ---------------------------------------------------------------- grammar
def test_intent_schema_covers_every_tool_once():
    s = intent_schema()
    plan, reply = s["oneOf"]
    variants = plan["properties"]["calls"]["items"]["oneOf"]
    names = [v["properties"]["tool"]["const"] for v in variants]
    # every tool except stop (stop is handled before the model; the model can't choose it: INC-0042), each tool at
    # least once (edit_motion may have one variant per op: test_intent_schema_tight.py); args are checked there
    assert set(names) == set(TOOLS) - {"stop"}
    assert plan["properties"]["calls"]["maxItems"] == 4 and reply["properties"]["reply"]["type"] == "string"
    assert "walk_mode" in TOOLS
    assert check_schema({"on": True}, TOOLS["walk_mode"]["parameters"]) == []
    assert check_schema({"on": "yes"}, TOOLS["walk_mode"]["parameters"]) != []


# ---------------------------------------------------------------- every mode through the mock LLM
def test_copy_me_and_walk_mode_on_off():
    a, _ = agent_with({"copy me": J(("switch_mode", {"mode": "camera"})),
                       "turn walking off": J(("walk_mode", {"on": False})),
                       "turn walking on": J(("walk_mode", {"on": True}))})
    r = a.say("copy me")
    assert r.path == "llm" and r.outcome == "done" and a.robot.mode == "camera"
    r = a.say("turn walking off")
    assert r.outcome == "done" and r.reply == "Walking off." and a.robot.walk_enabled is False
    r = a.say("turn walking on")
    assert r.outcome == "done" and r.reply == "Walking on." and a.robot.walk_enabled is True


def test_walk_mode_flag_off_is_refused_honestly():
    flags = {k: v for k, v in ALL_ON.items() if k not in ("camera_walk_kinematic", "camera_full_body")}
    a, _ = agent_with({"walk mode on": J(("walk_mode", {"on": True}))}, flags=flags)
    r = a.say("walk mode on")
    assert r.outcome == "refused" and "switched off" in r.reply and a.robot.walk_enabled is not True


def test_walk_mode_unconfirmed_is_not_claimed():
    a, _ = agent_with({"walk mode off": J(("walk_mode", {"on": False}))})
    a.robot.confirm_walk = False                          # robot does not confirm the change
    r = a.say("walk mode off")
    assert r.outcome == "failed" and "didn't confirm" in r.reply


def test_router_walk_phrases_without_llm():
    a = build_agent(flags=ALL_ON)
    for text, on in (("walk mode off", False), ("enable walking", True), ("disable walking", False), ("walking on", True)):
        r = a.say(text)
        assert r.outcome == "done" and a.robot.walk_enabled is on, (text, r.reply)


def test_teach_intents_through_llm():
    a, _ = agent_with({"record a move called hop": J(("teach_start", {"name": "hop"})),
                       "finished": J(("teach_save", {})),
                       "what do you know": J(("teach_list", {})),
                       "call hop jump instead": J(("teach_rename", {"name": "hop", "new_name": "jump"})),
                       "show jump": J(("teach_play", {"name": "jump"})),
                       "forget jump": J(("teach_delete", {"name": "jump"}))})
    assert a.say("record a move called hop").outcome == "done" and a.robot.mode == "teach"
    for k in range(90):
        s = np.sin(np.pi * k / 89)
        a.robot.feed_camera(k / 30, {"right_shoulder_roll_joint": -0.3 - 0.3 * s, "left_elbow_joint": 0.4 + 0.4 * s})
    r = a.say("finished")
    assert r.outcome == "done" and r.reply.startswith("Saved 'hop'"), r.reply
    assert "'hop'" in a.say("what do you know").reply
    assert a.say("call hop jump instead").outcome == "done"
    r = a.say("show jump")
    assert r.outcome == "done" and a.robot.executed[-1]["name"] == "jump"
    assert a.say("forget jump").outcome == "done" and a.library.list() == []


@pytest.mark.parametrize("utt,name", [("give me a wave", "wave"), ("bust a move", "dance")])
def test_builtin_motions_through_llm(utt, name):
    a, _ = agent_with({utt: J(("play_motion", {"name": name}))})
    r = a.say(utt)
    assert r.outcome == "done" and a.robot.executed[-1]["name"] == name


# ---------------------------------------------------------------- stop always wins
@pytest.mark.parametrize("utt", ["stop", "STOP now", "wave and then stop", "please stop walking", "emergency"])
def test_stop_never_reaches_the_llm(utt):
    a, llm = agent_with({utt: J(("play_motion", {"name": "wave"}))})
    a.say("x") if False else None
    r = a.say(utt)
    assert r.outcome == "stopped" and llm.calls == [] and a.robot.executed == []


def test_stop_during_motion_cancels():
    a, llm = agent_with({"dance": J(("play_motion", {"name": "dance"}))})
    a.say("dance", wait=False)
    assert a.robot.running
    r = a.say("stop")
    assert r.outcome == "stopped" and not a.robot.running and len(llm.calls) == 1


# ---------------------------------------------------------------- honest failures, nothing executed
@pytest.mark.parametrize("raw", [
    "I think you want a wave!",                                                 # no JSON
    J(("fly", {})),                                                             # unknown tool
    J(("switch_mode", {"mode": "fly"})),                                        # bad enum
    J(("walk_mode", {"on": "yes"})),                                            # bad type
    J(*[("play_motion", {"name": "wave"})] * 5),                                # > 4 calls
    J(("edit_motion", {"op": "speed", "args": {"factor": 50}})),                # out of bounds
])
def test_bad_plans_execute_nothing(raw):
    a, _ = agent_with({"do something": raw})
    r = a.say("do something")
    assert a.robot.executed == [] and r.outcome in ("clarify", "refused", "failed"), (r.outcome, r.reply)
    assert not r.reply.lower().startswith("i waved")


def test_llm_down_router_still_serves():
    a = build_agent(llm=FakeLLM({}), flags=ALL_ON)                              # every call raises LLMUnavailable
    r = a.say("wave")
    assert r.outcome == "done" and r.path == "router" and a.robot.executed[-1]["name"] == "wave"
