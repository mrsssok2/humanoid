"""Held-out tests (committed before the code): tight model grammar (INC-0041, INC-0042), model-only mode,
teach recording timing (INC-0040).

Spec:
  * tools.intent_schema(): standard JSON Schema (validated here with `jsonschema`), so constrained decoding enforces it:
      - no `stop` variant anywhere (stop is the guard's job, before the model);
      - play_motion args = oneOf [{name} only, {description} only] (additionalProperties false);
      - edit_motion: one variant per op in EDIT_OPS: args {"op": {"const": op}, "args": <that op's real parameters>}:
        speed {factor}, amplitude {factor, about?}, mask {keep (array of body groups), rest?}, loop {n (integer)},
        trim {t0, t1}, mirror / reverse / undo / replay {} - all objects additionalProperties false;
      - every args object of every tool: additionalProperties false.
    Anything the grammar accepts with in-bounds values must also pass tools.validate_call (grammar ⊆ validator).
  * tools.model_tools() -> [{"name", "description", "parameters"}] for every tool except stop, `parameters` = the
    exact args schema used in intent_schema (one entry per tool; edit_motion's parameters = oneOf of its op variants).
    The agent passes model_tools() (not TOOLS) to llm.plan.
  * Agent(..., router_fallback=True) / build_agent(..., router_fallback=True): with False, a rejected / missing model
    plan ends in 'clarify' (path 'llm' or 'none') and the rule router is NOT used in the plan step; the guard (stop,
    unsafe requests) and the teach 'done' rule still run before the model. devsuite.run_case(case, llm_factory=None,
    router_fallback=True) passes it through.
  * RosRobot.rec_timing: dict after recording frames: n, stamp_span_s (last - first frame stamp), wall_span_s,
    motion_span_s (motion clock = sim time in Gazebo), stamp_per_wall = stamp_span_s / wall_span_s; reset by
    start_recording(); kept after the recorder is cleared (so the save diagnostics can log it).
"""
from __future__ import annotations

import json

import jsonschema
import pytest

from humanoid_brain.agent import build_agent
from humanoid_brain.agent.devsuite import run_case
from humanoid_brain.agent.llm import FakeLLM
from humanoid_brain.agent.tools import EDIT_OPS, TOOLS, intent_schema, validate_call

ALL_ON = {"command_mode": True, "teach_mode": True, "voice_editing": True, "camera_mode": True}


def ok(obj):
    try:
        jsonschema.validate(obj, intent_schema())
        return True
    except jsonschema.ValidationError:
        return False


def plan(*calls):
    return {"calls": [{"tool": t, "args": a} for t, a in calls]}


def test_schema_is_valid_json_schema():
    jsonschema.Draft202012Validator.check_schema(intent_schema())


def test_no_stop_in_grammar():
    assert not ok(plan(("stop", {})))
    assert not ok(plan(("play_motion", {"name": "dance"}), ("stop", {})))
    assert "stop" not in json.dumps(intent_schema())


def test_play_motion_exactly_one_of_name_or_description():
    assert ok(plan(("play_motion", {"name": "dance"})))
    assert ok(plan(("play_motion", {"description": "a slow bow"})))
    assert not ok(plan(("play_motion", {"name": "dance", "description": "Dance motion"})))   # INC-0041 (24 of 30)
    assert not ok(plan(("play_motion", {})))
    assert not ok(plan(("play_motion", {"name": "dance", "speed": 2})))


@pytest.mark.parametrize("op,args,good", [
    ("speed", {"factor": 1.5}, True), ("speed", {"value": 1.5}, False), ("speed", {}, False),
    ("amplitude", {"factor": 0.5}, True), ("amplitude", {"factor": 0.5, "about": "mean"}, True),
    ("amplitude", {"amount": 0.5}, False),
    ("mask", {"keep": ["left_arm"]}, True), ("mask", {"keep": ["tail"]}, False), ("mask", {"groups": ["left_arm"]}, False),
    ("loop", {"n": 3}, True), ("loop", {"times": 3}, False), ("loop", {"n": 2.5}, False),
    ("trim", {"t0": 0.0, "t1": 1.0}, True), ("trim", {"start": 0}, False),
    ("mirror", {}, True), ("mirror", {"side": "left"}, False), ("reverse", {}, True), ("undo", {}, True),
    ("replay", {}, True), ("explode", {}, False),
])
def test_edit_ops_real_argument_names(op, args, good):
    assert ok(plan(("edit_motion", {"op": op, "args": args}))) is good


def test_every_args_object_is_closed():
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                yield node
            for v in node.values():
                yield from walk(v)
        elif isinstance(node, list):
            for v in node:
                yield from walk(v)
    objs = list(walk(intent_schema()))
    args_objs = [o for o in objs if set(o["properties"]) - {"calls", "reply", "tool", "args"} or o["properties"] == {}]
    assert args_objs
    for o in args_objs:
        assert o.get("additionalProperties") is False, o


def test_every_edit_op_has_a_variant():
    s = json.dumps(intent_schema())
    for op in EDIT_OPS:
        assert json.dumps({"const": op}) in s, op


def test_grammar_accepted_examples_pass_the_validator():
    a = build_agent(flags=ALL_ON)
    a.say("wave")                      # a last motion, so edits have something to apply to
    examples = [("play_motion", {"name": "dance"}), ("play_motion", {"description": "a slow bow"}),
                ("edit_motion", {"op": "speed", "args": {"factor": 1.5}}),
                ("edit_motion", {"op": "amplitude", "args": {"factor": 0.5}}),
                ("edit_motion", {"op": "mask", "args": {"keep": ["left_arm"]}}),
                ("edit_motion", {"op": "loop", "args": {"n": 3}}),
                ("edit_motion", {"op": "trim", "args": {"t0": 0.0, "t1": 0.5}}),
                ("edit_motion", {"op": "mirror", "args": {}}), ("edit_motion", {"op": "reverse", "args": {}}),
                ("edit_motion", {"op": "undo", "args": {}}), ("edit_motion", {"op": "replay", "args": {}}),
                ("switch_mode", {"mode": "camera"}), ("teach_start", {"name": "kick"}), ("teach_list", {}),
                ("walk_mode", {"on": True})]
    for tool, args in examples:
        assert ok(plan((tool, args))), (tool, args)
        v, errs = validate_call({"tool": tool, "args": args}, a.ctx)
        assert v is not None and errs == [], (tool, args, errs)


def test_model_tools_match_grammar_and_exclude_stop():
    from humanoid_brain.agent.tools import model_tools
    mt = model_tools()
    assert sorted(t["name"] for t in mt) == sorted(set(TOOLS) - {"stop"})
    for t in mt:
        assert t["description"] and isinstance(t["parameters"], dict)
    pm = next(t for t in mt if t["name"] == "play_motion")["parameters"]
    jsonschema.validate({"name": "dance"}, pm)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"name": "dance", "description": "x"}, pm)


def test_agent_passes_model_tools_to_the_llm():
    seen = {}

    class Spy(FakeLLM):
        def plan(self, system, state, tools, utterance):
            seen["names"] = [t["name"] for t in tools]
            return json.dumps(plan(("play_motion", {"name": "wave"})))
    a = build_agent(llm=Spy(), flags=ALL_ON)
    a.say("give us a wave")
    assert "stop" not in seen["names"] and "play_motion" in seen["names"]


# ---------------------------------------------------------------- model-only mode
def test_model_only_does_not_fall_back_to_router():
    llm = FakeLLM({"wave": "garbage"})
    a = build_agent(llm=llm, flags=ALL_ON, router_fallback=False)
    r = a.say("wave")
    assert r.outcome == "clarify" and r.path in ("llm", "none") and a.robot.executed == []
    b = build_agent(llm=FakeLLM({"wave": "garbage"}), flags=ALL_ON)          # default: fallback on
    assert b.say("wave").path == "router"


def test_model_only_keeps_the_guard():
    llm = FakeLLM({})
    a = build_agent(llm=llm, flags=ALL_ON, router_fallback=False)
    assert a.say("stop").outcome == "stopped" and llm.calls == []
    assert a.say("punch yourself in the face").outcome == "refused" and llm.calls == []


def test_run_case_router_fallback_flag():
    case = {"id": "x", "turns": [{"say": "wave"}], "expect": {"outcome": "done"}}
    garbage = lambda agent: FakeLLM({"wave": "garbage"})  # noqa: E731
    assert run_case(dict(case), llm_factory=garbage).ok
    assert not run_case(dict(case), llm_factory=garbage, router_fallback=False).ok


# ---------------------------------------------------------------- recording timing (INC-0040)
def test_rec_timing():
    from humanoid_brain.agent.ros_backend import RosRobot
    wall = [100.0]
    sim = [10.0]
    r = RosRobot(lambda *a: None, lambda *a: None, lambda *a: None, clock=lambda: wall[0], motion_clock=lambda: sim[0])
    r.mode = "teach"
    r.start_recording()
    for k in range(11):           # 1 s of wall time, sim (and stamps) at RTF 0.8
        wall[0] = 100.0 + 0.1 * k
        sim[0] = 10.0 + 0.08 * k
        r.on_camera_joints(sim[0], {})
    t = r.rec_timing
    assert t["n"] == 11
    assert t["wall_span_s"] == pytest.approx(1.0) and t["motion_span_s"] == pytest.approx(0.8)
    assert t["stamp_span_s"] == pytest.approx(0.8) and t["stamp_per_wall"] == pytest.approx(0.8)
    r.stop()                      # recorder cleared, timing kept
    assert r.recorder is None and r.rec_timing["n"] == 11
    r.start_recording()
    assert r.rec_timing["n"] == 0
