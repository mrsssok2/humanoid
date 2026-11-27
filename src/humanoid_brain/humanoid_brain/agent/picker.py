"""Constrained JSON picker: raw LLM text -> validated tool calls (or a reply), never trusted.

1. extract one JSON object (tolerates ```json fences and prose around it; nothing else is repaired)
2. shape check against PLAN_SCHEMA (<= 4 calls)
3. every call through tools.validate_call; any invalid call rejects the whole plan
4. a `stop` anywhere -> the plan becomes just [stop]
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .tools import validate_call  # noqa: F401  (re-exported for the agent)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


@dataclass
class PickResult:
    ok: bool
    calls: list = field(default_factory=list)
    reply: str | None = None
    errors: list = field(default_factory=list)


def extract_json(raw: str):
    if not isinstance(raw, str):
        return None
    m = _FENCE.search(raw)
    text = m.group(1) if m else raw
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def pick(raw: str, ctx) -> PickResult:
    obj = extract_json(raw)
    if not isinstance(obj, dict):
        return PickResult(False, errors=["no JSON object in model output"])
    if set(obj) - {"calls", "reply"}:
        return PickResult(False, errors=[f"unexpected keys {sorted(set(obj) - {'calls', 'reply'})}"])
    if "calls" not in obj:
        r = obj.get("reply")
        return PickResult(isinstance(r, str) and 0 < len(r) <= 300, reply=r if isinstance(r, str) else None,
                          errors=[] if isinstance(r, str) else ["reply must be a string"])
    calls = obj["calls"]
    if not isinstance(calls, list) or not 1 <= len(calls) <= 4:
        return PickResult(False, errors=["calls must be a list of 1-4 calls"])
    if any(isinstance(c, dict) and c.get("tool") == "stop" for c in calls):
        return PickResult(True, calls=[{"tool": "stop", "args": {}}])
    out, errs = [], []
    for i, c in enumerate(calls):
        v, e = validate_call(c, ctx)
        errs += [f"call {i}: {x}" for x in e]
        if v:
            out.append(v)
    if errs:
        return PickResult(False, errors=errs)
    return PickResult(True, calls=out)
