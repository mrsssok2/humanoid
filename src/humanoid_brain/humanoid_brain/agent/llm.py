"""LLM protocol for the command-mode planner + a scripted fake for tests (Gurdy 3.0 pattern).

plan(system, state, tools, utterance) -> raw text that should be ONE JSON object:
    {"calls": [{"tool": name, "args": {...}}, ...]}   or   {"reply": "question / refusal text"}
The real model (Ollama with `format=<PLAN_SCHEMA>` for constrained decoding) only has to match this; the
picker validates whatever comes back and never trusts it.
"""
from __future__ import annotations

from typing import Protocol


class LLMUnavailable(RuntimeError):
    """Model not reachable / not loaded. The agent falls back to the rule router."""


class LLM(Protocol):
    def plan(self, system: str, state: str, tools: list[dict], utterance: str) -> str: ...


class FakeLLM:
    """script: utterance -> raw output string, or callable(**call) -> string. Every call is recorded first.
    Unscripted utterances raise `raise_on_missing` (default LLMUnavailable)."""

    def __init__(self, script: dict | None = None, raise_on_missing: Exception | None = None):
        self.script = dict(script or {})
        self.raise_on_missing = raise_on_missing
        self.calls: list[dict] = []

    def plan(self, system, state, tools, utterance):
        call = {"system": system, "state": state, "n_tools": len(tools), "utterance": utterance}
        self.calls.append(call)
        if utterance not in self.script:
            raise self.raise_on_missing or LLMUnavailable(f"no scripted output for {utterance!r}")
        out = self.script[utterance]
        return out(**call) if callable(out) else out
