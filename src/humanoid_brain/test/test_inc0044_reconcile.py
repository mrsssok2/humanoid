"""Held-out tests (committed before the fix): INC-0044 - the model's VALID plans executed semantic errors in voice run 2.
Each case replays the exact raw output a real model produced (docs/results/data/voice2/*/calls.jsonl) through FakeLLM.

Spec: humanoid_brain.agent.reconcile.reconcile(text, model_calls, ctx) -> list of calls (validated again by the agent),
applied by the agent to every model plan that passed the validator, when Agent(reconcile=True) (default).
The rule router's deterministic reading of the SAME utterance wins only in these cases:
  1. edit factors: a model edit_motion whose op the router also parses (faster / slower / bigger / smaller / twice as
     fast / half speed / N times) takes the router's args (fixed, tested conventions);
  2. edit vs new motion: the router parses the utterance as edit(s) of the last motion and the model planned a new
     motion (play_motion) -> the router's edits;
  3. "do / play / show my X": always the user's saved move X (router: teach_play X); X not taught -> clarify, nothing runs;
  4. names as said: a name / new_name the model changed (e.g. 'victory_dance') -> the name as said by the user
     (the router's name for the same tool, or the model name with '_' -> ' ' when that form is in the utterance).
Everything else of the model plan is kept. Agent(router_fallback=False) (model-only measurement) also turns reconcile
off, so model-only numbers stay a pure model measurement. Stop / unsafe guards are unchanged (before the model).
"""
from __future__ import annotations

import pytest

from humanoid_brain.agent import build_agent
from humanoid_brain.agent.llm import FakeLLM

ALL_ON = {"command_mode": True, "teach_mode": True, "voice_editing": True, "camera_mode": True}
WAVE = '{"calls": [{"tool": "play_motion", "args": {"name": "wave"}}]}'
BOW = '{"calls": [{"tool": "play_motion", "args": {"name": "bow"}}]}'
DANCE = '{"calls": [{"tool": "play_motion", "args": {"name": "dance"}}]}'


def agent(script, **kw):
    return build_agent(llm=FakeLLM(script), flags=ALL_ON, **kw)


# ---- 1. edit factors (real outputs: qwen2.5:7b run 2)
@pytest.mark.parametrize("first,first_raw,utt,raw,want", [
    ("wave", WAVE, "do it faster", '{"calls": [{"tool": "edit_motion", "args": {"op": "speed", "args": {"factor": 2.0}}}]}', "1.5x speed"),
    ("wave", WAVE, "slower please", '{"calls": [{"tool": "edit_motion", "args": {"op": "speed", "args": {"factor": 0.5}}}]}', "0.67x speed"),
    ("take a bow", BOW, "make it smaller", '{"calls": [{"tool": "edit_motion", "args": {"op": "amplitude", "args": {"factor": 0.8}}}] }', "0.75x size"),
])
def test_edit_factor_conventions(first, first_raw, utt, raw, want):
    a = agent({first: first_raw, utt: raw})
    a.say(first)
    r = a.say(utt)
    assert r.outcome == "done" and r.path == "llm", r.reply
    assert want in r.reply and len(a.robot.executed) == 2


def test_explicit_factor_kept_when_router_agrees():
    a = agent({"wave": WAVE, "twice as fast":
               '{"calls": [{"tool": "edit_motion", "args": {"op": "speed", "args": {"factor": 2.0}}}]}'})
    a.say("wave")
    r = a.say("twice as fast")
    assert r.calls[0]["args"]["args"] == {"factor": 2.0}


def test_unparsed_edit_keeps_model_args():
    a = agent({"wave": WAVE, "with a bit more pep":
               '{"calls": [{"tool": "edit_motion", "args": {"op": "speed", "args": {"factor": 1.2}}}]}'})
    a.say("wave")
    r = a.say("with a bit more pep")       # the router has no reading of this phrase: the model's value stands
    assert r.outcome == "done" and r.calls[0]["args"]["args"] == {"factor": 1.2}


# ---- 2. reverse edit vs new motion (real output: qwen2.5:7b run 2)
def test_backwards_is_the_reverse_edit_not_a_new_motion():
    a = agent({"dance": DANCE, "now backwards": '{"calls": [{"tool": "play_motion", "args": {"description": "backwards"}}]}'})
    a.say("dance")
    r = a.say("now backwards")
    assert r.outcome == "done" and "reversed" in r.reply.lower()
    assert [c["tool"] for c in r.calls] == ["edit_motion"] and r.calls[0]["args"]["op"] == "reverse"


def test_new_motion_kept_when_router_sees_no_edit():
    a = agent({"dance": DANCE, "now take a bow": BOW})
    a.say("dance")
    r = a.say("now take a bow")
    assert [c["tool"] for c in r.calls] == ["play_motion"]


# ---- 3. "my X" = the user's saved move (real output: qwen2.5:7b + gemma3:4b run 2)
def test_untaught_my_move_asks_and_does_nothing():
    a = agent({"do my robot dance": DANCE})
    r = a.say("do my robot dance")
    assert r.outcome == "clarify" and a.robot.executed == []
    assert "robot dance" in r.reply.lower()


def test_taught_my_move_plays_the_saved_one():
    a = agent({"learn this move and call it robot dance":
               '{"calls": [{"tool": "teach_start", "args": {"name": "robot dance"}}]}', "do my robot dance": DANCE})
    a.say("learn this move and call it robot dance")
    from humanoid_brain.agent.devsuite import _demo
    _demo(a, 60)
    a.say("done")
    r = a.say("do my robot dance")
    assert r.outcome == "done" and [c["tool"] for c in r.calls] == ["teach_play"]
    assert r.calls[0]["args"]["name"] == "robot dance"


# ---- 4. names as said (real output: qwen2.5:7b run 2)
def test_names_kept_as_said():
    a = agent({"learn this move and call it victory dance":
               '{"calls": [{"tool": "teach_start", "args": {"name": "victory_dance", "seconds": 10}}]}',
               "do my victory dance": '{"calls": [{"tool": "teach_play", "args": {"name": "victory_dance"}}]}'})
    r = a.say("learn this move and call it victory dance")
    assert "'victory dance'" in r.reply
    from humanoid_brain.agent.devsuite import _demo
    _demo(a, 60)
    a.say("done")
    assert {i.name for i in a.library.list()} == {"victory dance"}
    r = a.say("do my victory dance")
    assert r.outcome == "done" and r.claims == ["victory dance"]


def test_underscore_names_the_user_said_are_kept():
    a = agent({"call it left_kick": '{"calls": [{"tool": "teach_start", "args": {"name": "left_kick"}}]}'})
    r = a.say("call it left_kick")
    assert "'left_kick'" in r.reply


# ---- model-only stays pure
def test_model_only_mode_does_not_reconcile():
    a = agent({"wave": WAVE, "do it faster":
               '{"calls": [{"tool": "edit_motion", "args": {"op": "speed", "args": {"factor": 2.0}}}]}'},
              router_fallback=False)
    a.say("wave")
    r = a.say("do it faster")
    assert r.calls and r.calls[0]["args"]["args"] == {"factor": 2.0}
