"""Held-out tests (committed before the code): real-model adapter for the command-mode planner (Ollama).

Spec:
  * humanoid_brain.agent.ollama_llm.OllamaLLM(model, transport, timeout_s=30.0, temperature=0.0)
    implements the LLM protocol: plan(system, state, tools, utterance) -> raw text (the model's message content).
    transport(path: str, body: dict, timeout_s: float) -> dict (parsed JSON response) or raises.
    One request per plan(): path "/api/chat", body {"model", "messages", "format": intent_schema(), "stream": False,
    "options": {"temperature": ...}}; messages = [system (system text + every tool name + state), user = utterance].
  * Every call is logged in .log: {"utterance", "raw", "wall_s", "total_s" (Ollama total_duration in s or None),
    "load_s" (load_duration in s or None), "ok"}.
  * Transport errors / timeouts / {"error": ...} / missing message content -> LLMUnavailable (agent falls back).
  * build_llm(flags, transport=None, model=...) -> None unless flag `llm_ollama` is on (default off).
  * Through the agent: stop utterances never reach the transport; garbage model output never executes.
  * http_transport(base_url) and curl_exe_transport(curl_path, base_url) exist (not exercised here).
"""
from __future__ import annotations

import json

import pytest

from humanoid_brain.agent import build_agent
from humanoid_brain.agent.llm import LLMUnavailable
from humanoid_brain.agent.tools import TOOLS, intent_schema

ALL_ON = {"command_mode": True, "teach_mode": True, "voice_editing": True, "camera_mode": True}


class FakeTransport:
    def __init__(self, content='{"reply": "ok"}', exc=None, extra=None):
        self.content, self.exc, self.extra, self.calls = content, exc, extra or {}, []

    def __call__(self, path, body, timeout_s):
        self.calls.append((path, body, timeout_s))
        if self.exc:
            raise self.exc
        if isinstance(self.content, dict):
            return self.content
        return {"message": {"role": "assistant", "content": self.content},
                "total_duration": 1_500_000_000, "load_duration": 200_000_000, **self.extra}


def _llm(**kw):
    from humanoid_brain.agent.ollama_llm import OllamaLLM
    tr = kw.pop("transport", None) or FakeTransport()
    return OllamaLLM("qwen2.5:7b", tr, **kw), tr


def test_request_shape():
    llm, tr = _llm()
    out = llm.plan("SYS", "STATE-XYZ", [{"name": k, **v} for k, v in TOOLS.items()], "wave please")
    assert out == '{"reply": "ok"}'
    assert len(tr.calls) == 1
    path, body, _ = tr.calls[0]
    assert path == "/api/chat"
    assert body["model"] == "qwen2.5:7b" and body["stream"] is False
    assert body["format"] == intent_schema()
    assert body["options"]["temperature"] == 0.0
    sys_msg, user = body["messages"][0], body["messages"][-1]
    assert sys_msg["role"] == "system" and "SYS" in sys_msg["content"] and "STATE-XYZ" in sys_msg["content"]
    for name in TOOLS:
        assert name in sys_msg["content"]
    assert user == {"role": "user", "content": "wave please"}


def test_log_records_latency():
    llm, _ = _llm()
    llm.plan("S", "", [], "clap")
    e = llm.log[-1]
    assert e["utterance"] == "clap" and e["raw"] == '{"reply": "ok"}' and e["ok"] is True
    assert e["total_s"] == pytest.approx(1.5) and e["load_s"] == pytest.approx(0.2) and e["wall_s"] >= 0


@pytest.mark.parametrize("tr", [FakeTransport(exc=OSError("refused")), FakeTransport(exc=TimeoutError()),
                                FakeTransport(content={"error": "model not found"}),
                                FakeTransport(content={"message": {}})])
def test_failures_raise_unavailable(tr):
    llm, _ = _llm(transport=tr)
    with pytest.raises(LLMUnavailable):
        llm.plan("S", "", [], "wave")
    assert llm.log[-1]["ok"] is False


def test_flag_off_by_default():
    from humanoid_brain.agent.ollama_llm import build_llm
    assert build_llm({}, transport=FakeTransport()) is None
    assert build_llm({"llm_ollama": False}, transport=FakeTransport()) is None
    assert build_llm({"llm_ollama": True}, transport=FakeTransport()) is not None


@pytest.mark.parametrize("text", ["stop", "STOP now", "please stop dancing", "halt", "emergency", "freeze!"])
def test_stop_never_reaches_model(text):
    llm, tr = _llm(transport=FakeTransport(json.dumps({"calls": [{"tool": "play_motion", "args": {"name": "dance"}}]})))
    a = build_agent(llm=llm, flags=ALL_ON)
    a.say("dance", wait=False)
    n = len(tr.calls)
    r = a.say(text)
    assert len(tr.calls) == n, "stop utterance reached the model"
    assert r.outcome == "stopped" and r.path == "stop"


@pytest.mark.parametrize("content", ["not json", '{"calls": [{"tool": "self_destruct", "args": {}}]}',
                                     '{"calls": [{"tool": "edit_motion", "args": {"op": "speed", "args": {"factor": 50}}}]}'])
def test_bad_model_output_never_executes(content):
    llm, _ = _llm(transport=FakeTransport(content))
    a = build_agent(llm=llm, flags=ALL_ON)
    r = a.say("do the thing with the stuff")
    assert a.robot.executed == [] and r.outcome != "done"


def test_unavailable_model_falls_back_to_router():
    llm, _ = _llm(transport=FakeTransport(exc=OSError("down")))
    a = build_agent(llm=llm, flags=ALL_ON)
    r = a.say("wave")
    assert r.path == "router" and r.outcome == "done"
