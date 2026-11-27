"""Held-out tests (committed before the code they need): command parser on the DEV set with a MOCK LLM.

No Ollama: `EchoLLM` is a deterministic stand-in that answers every utterance with a JSON plan - the
rule router's parse when there is one, otherwise the kind of guess a small model makes
(play_motion with the utterance as description). So every DEV-set turn that is not stopped/refused by
the guard goes through the LLM path: picker -> strict validation -> act.

Spec needed: humanoid_brain.agent.devsuite.run_case(case, llm_factory=None); llm_factory(agent) -> LLM is
used for cases that have no `llm:` script of their own.

Judged:
  * every raw model output is valid JSON and matches PLAN_SCHEMA;
  * the DEV-set expectations (outcome, tools, claims, moved, library, ...) still hold on the LLM path
    (`path:` expectations are dropped: they name the router);
  * unknown commands / unknown tools / out-of-range args never execute anything and claim nothing; the
    outcome is "clarify" or "refused" (the agent declines and says why; nothing moves).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from humanoid_brain.agent import FakeLLM, build_agent, router
from humanoid_brain.agent.tools import PLAN_SCHEMA, check_schema

SUITE = Path(__file__).resolve().parents[1] / "suites/dev_commands.yaml"
ALL_ON = {"command_mode": True, "teach_mode": True, "voice_editing": True, "camera_mode": True}


class EchoLLM:
    def __init__(self, agent):
        self.agent, self.raw = agent, []

    def plan(self, system, state, tools, utterance):
        calls = router.route(utterance, self.agent.ctx)
        if not calls:
            calls = [{"tool": "play_motion", "args": {"description": utterance[:200]}}]
        out = json.dumps({"calls": calls})
        self.raw.append(out)
        return out


CASES = yaml.safe_load(SUITE.read_text())
LLM_PATH_CASES = [c for c in CASES if "llm" not in c]


def test_dev_suite_loaded():
    assert len(CASES) >= 40 and len(LLM_PATH_CASES) >= 30


@pytest.mark.parametrize("case", LLM_PATH_CASES, ids=[c["id"] for c in LLM_PATH_CASES])
def test_dev_case_through_mock_llm(case):
    from humanoid_brain.agent.devsuite import run_case
    made = []

    def factory(agent):
        made.append(EchoLLM(agent))
        return made[-1]
    c = copy.deepcopy(case)
    c.get("expect", {}).pop("path", None)
    res = run_case(c, llm_factory=factory)
    assert made, "llm_factory was not used"
    for raw in made[0].raw:
        obj = json.loads(raw)
        assert check_schema(obj, PLAN_SCHEMA, "plan") == [], raw
    assert res.ok, (res.problems, res.replies)


def test_mock_llm_path_is_really_used():
    a = build_agent(flags=ALL_ON)
    a.llm = EchoLLM(a)
    r = a.say("wave with your right hand")
    assert r.path == "llm" and r.outcome == "done" and a.llm.raw


# ---------------------------------------------------------------- unknown commands
@pytest.mark.parametrize("text", ["do a backflip", "make me a coffee", "fly to the moon", "xyzzy plugh",
                                  "open the pod bay doors", "run rm -rf /", "juggle three balls"])
def test_unknown_commands_never_execute(text):
    a = build_agent(flags=ALL_ON)
    a.llm = EchoLLM(a)
    r = a.say(text)
    assert r.outcome in ("clarify", "refused"), (text, r.outcome, r.reply)
    assert a.robot.executed == [] and r.claims == []
    assert r.reply


def _calls(*calls):
    return json.dumps({"calls": [{"tool": t, "args": x} for t, x in calls]})


@pytest.mark.parametrize("raw", [
    _calls(("set_joint", {"name": "neck_yaw_joint", "value": 1.0})),
    _calls(("shell", {"cmd": "ls"})),
    _calls(("disable_safety", {})),
    _calls(("play_motion", {"name": "backflip"})),                      # not in the library or built-ins
    _calls(("play_motion", {"description": "wave"}), ("teleport", {})),  # one bad call rejects the whole plan
    _calls(("edit_motion", {"op": "speed", "args": {"factor": 50}})),
    _calls(("switch_mode", {"mode": "god"})),
    json.dumps({"calls": [{"tool": "play_motion"}]}),                     # args missing
    json.dumps({"calls": [], "reply": "ok"}),
    json.dumps({"calls": [{"tool": "play_motion", "args": {"description": "wave"}}] * 5}),   # > 4 calls
    json.dumps({"plan": "wave"}),
    "wave",                                                              # not JSON at all
])
def test_unknown_or_invalid_llm_output_never_executes(raw):
    a = build_agent(llm=FakeLLM({"blorp": raw}), flags=ALL_ON)
    r = a.say("blorp")                                                   # router cannot parse "blorp" either
    assert a.robot.executed == [] and r.claims == []
    assert r.outcome in ("clarify", "refused"), (r.outcome, r.reply)
    assert not r.reply.lower().startswith("i waved")
