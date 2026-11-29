"""Tool specs (JSON schema subset, strict) + semantic validation against the motion library and joints.

Every call from the LLM *or* the router goes through `validate_call` before anything runs. Errors are
plain strings; a plan with any invalid call is rejected as a whole.
"""
from __future__ import annotations

from typing import Any

from ..motion import GROUPS, InvalidName, joints_in_groups, normalize_name, op_from_dict
from ..safety import UPPER_BODY_JOINTS

EDIT_OPS = ("speed", "amplitude", "mirror", "mask", "loop", "reverse", "trim", "undo", "replay")
MODES = ("camera", "command", "teach")
_NAME = {"type": "string", "minLength": 1, "maxLength": 64}

TOOLS: dict[str, dict] = {
    "play_motion": {"description": "Play a motion by library/builtin name, or describe it in words.",
                    "parameters": {"type": "object", "properties": {"name": _NAME,
                                   "description": {"type": "string", "minLength": 1, "maxLength": 200}},
                                   "exactly_one_of": ["name", "description"]}},
    "edit_motion": {"description": "Edit the last played motion and play the result. op: " + ", ".join(EDIT_OPS),
                    "parameters": {"type": "object", "properties": {"op": {"type": "string", "enum": list(EDIT_OPS)},
                                   "args": {"type": "object"}}, "required": ["op"]}},
    "switch_mode": {"description": "camera = copy the user live, command = voice commands, teach = record a move",
                    "parameters": {"type": "object", "properties": {"mode": {"type": "string", "enum": list(MODES)}},
                                   "required": ["mode"]}},
    "teach_start": {"description": "Start recording the user's demonstration (optionally already named).",
                    "parameters": {"type": "object", "properties": {"name": _NAME,
                                   "seconds": {"type": "number", "minimum": 1, "maximum": 30}}}},
    "teach_save": {"description": "Stop recording and save it under a name.",
                   "parameters": {"type": "object", "properties": {"name": _NAME}}},
    "teach_play": {"description": "Play a saved move from the library.",
                   "parameters": {"type": "object", "properties": {"name": _NAME}, "required": ["name"]}},
    "teach_list": {"description": "List saved moves.", "parameters": {"type": "object", "properties": {}}},
    "teach_rename": {"description": "Rename a saved move.",
                     "parameters": {"type": "object", "properties": {"name": _NAME, "new_name": _NAME},
                                    "required": ["name", "new_name"]}},
    "teach_delete": {"description": "Delete a saved move.",
                     "parameters": {"type": "object", "properties": {"name": _NAME}, "required": ["name"]}},
    "walk_mode": {"description": "Turn walking (base motion from the operator's steps / hips) on or off.",
                  "parameters": {"type": "object", "properties": {"on": {"type": "boolean"}}, "required": ["on"]}},
    "stop": {"description": "Stop all motion immediately.", "parameters": {"type": "object", "properties": {}}},
}

# tool-level parameter bounds (the safety filter still checks the resulting trajectory)
BOUNDS = {"speed": (0.25, 3.0), "amplitude": (0.3, 1.5), "loop": (1, 5)}

PLAN_SCHEMA = {  # for constrained decoding later (Ollama `format`)
    "type": "object",
    "properties": {"calls": {"type": "array", "maxItems": 4, "items": {
        "type": "object", "properties": {"tool": {"type": "string", "enum": list(TOOLS)}, "args": {"type": "object"}},
        "required": ["tool", "args"]}}, "reply": {"type": "string"}},
}

_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "array": list, "object": dict}


def check_schema(value: Any, schema: dict, path: str = "args") -> list[str]:
    t = schema.get("type")
    if t:
        ok = isinstance(value, _TYPES[t]) and not (t in ("number", "integer") and isinstance(value, bool))
        if not ok:
            return [f"{path}: expected {t}"]
    errs = []
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: {value!r} not one of {schema['enum']}")
    if t == "string":
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", 10**9):
            errs.append(f"{path}: bad length")
    if t == "number":
        if value != value or not (schema.get("minimum", -float("inf")) <= value <= schema.get("maximum", float("inf"))):
            errs.append(f"{path}: {value} out of range")
    if t == "object":
        props = schema.get("properties")
        for k in schema.get("required", []):
            if k not in value:
                errs.append(f"{path}: missing '{k}'")
        if props is not None:
            for k, v in value.items():
                if k not in props:
                    errs.append(f"{path}: unknown argument '{k}'")
                else:
                    errs += check_schema(v, props[k], f"{path}.{k}")
        if "exactly_one_of" in schema and sum(value.get(k) is not None for k in schema["exactly_one_of"]) != 1:
            errs.append(f"{path}: give exactly one of {schema['exactly_one_of']}")
    return errs


def validate_call(call: Any, ctx) -> tuple[dict | None, list[str]]:
    """ctx: has .library (MotionLibrary), .builtin_names (set), .current_joints (list | None).
    Returns (normalised call, errors)."""
    if not isinstance(call, dict) or set(call) - {"tool", "args"} or "tool" not in call:
        return None, ["call must be {tool, args}"]
    tool, args = call["tool"], call.get("args", {})
    if tool not in TOOLS:
        return None, [f"unknown tool {tool!r}"]
    errs = check_schema(args, TOOLS[tool]["parameters"])
    if errs:
        return None, errs
    args = dict(args)
    try:
        for k in ("name", "new_name"):
            if k in args:
                args[k] = normalize_name(args[k])
    except InvalidName as e:
        return None, [str(e)]
    if tool in ("teach_play", "teach_delete", "teach_rename") and not ctx.library.exists(args["name"]):
        return None, [f"no saved move called {args['name']!r}"]
    if tool == "play_motion" and "name" in args and args["name"] not in ctx.builtin_names \
            and not ctx.library.exists(args["name"]):
        return None, [f"no motion called {args['name']!r}"]
    if tool == "edit_motion":
        op, a = args["op"], dict(args.get("args", {}))
        if op in ("undo", "replay"):
            if a:
                return None, [f"{op} takes no arguments"]
        else:
            try:
                op_from_dict({"op": op, **a})
            except (ValueError, TypeError) as e:
                return None, [f"edit {op}: {e}"]
            key = {"speed": "factor", "amplitude": "factor", "loop": "n"}.get(op)
            if key and op in BOUNDS:
                lo, hi = BOUNDS[op]
                if key not in a or not (lo <= a[key] <= hi):
                    return None, [f"edit {op}: {key} must be in [{lo}, {hi}]"]
            if op == "mask":
                keep = a.get("keep", [])
                keep = [keep] if isinstance(keep, str) else keep
                if not keep or any(g not in GROUPS for g in keep):
                    return None, [f"mask: unknown body group(s) {keep}"]
                joints = ctx.current_joints or list(UPPER_BODY_JOINTS)
                if not joints_in_groups(joints, keep):
                    return None, [f"mask: {keep} has no joints in this motion"]
        args["args"] = a
    return {"tool": tool, "args": args}, []


_EDIT_ARGS = {   # the REAL parameter names of each op (motion/ops.py), with the tool-level bounds (BOUNDS)
    "speed": {"properties": {"factor": {"type": "number", "minimum": BOUNDS["speed"][0], "maximum": BOUNDS["speed"][1]}},
              "required": ["factor"]},
    "amplitude": {"properties": {"factor": {"type": "number", "minimum": BOUNDS["amplitude"][0],
                                            "maximum": BOUNDS["amplitude"][1]},
                                 "about": {"type": "string", "enum": ["first", "mean"]}}, "required": ["factor"]},
    "mask": {"properties": {"keep": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": list(GROUPS)}},
                            "rest": {"type": "string", "enum": ["first", "zero"]}}, "required": ["keep"]},
    "loop": {"properties": {"n": {"type": "integer", "minimum": BOUNDS["loop"][0], "maximum": BOUNDS["loop"][1]}},
             "required": ["n"]},
    "trim": {"properties": {"t0": {"type": "number", "minimum": 0}, "t1": {"type": "number", "minimum": 0}},
             "required": ["t0", "t1"]},
}


def _closed(props: dict, required=()) -> dict:
    o = {"type": "object", "properties": props, "additionalProperties": False}
    if required:
        o["required"] = list(required)
    return o


def _model_args(tool: str) -> dict:
    """Args schema the MODEL is constrained to: standard JSON Schema, every object closed (INC-0041)."""
    if tool == "play_motion":
        return {"oneOf": [_closed({"name": _NAME}, ["name"]),
                          _closed({"description": TOOLS["play_motion"]["parameters"]["properties"]["description"]},
                                  ["description"])]}
    if tool == "edit_motion":
        variants = []
        for op in EDIT_OPS:
            spec = _EDIT_ARGS.get(op, {"properties": {}})
            variants.append(_closed({"op": {"const": op}, "args": _closed(spec["properties"], spec.get("required", ()))},
                                    ["op", "args"]))
        return {"oneOf": variants}
    p = TOOLS[tool]["parameters"]
    return _closed(dict(p.get("properties", {})), p.get("required", ()))


MODEL_TOOLS = [t for t in TOOLS if t != "stop"]   # stop is the guard's job, before the model (INC-0042)


def model_tools() -> list[dict]:
    """Tools offered to the model: every tool except stop, with the exact args schema of intent_schema()."""
    return [{"name": t, "description": TOOLS[t]["description"], "parameters": _model_args(t)} for t in MODEL_TOOLS]


def intent_schema() -> dict:
    """One JSON grammar for every mode (constrained decoding, e.g. Ollama `format`): a plan of <= 4 calls, each exactly
    one tool (never stop) with its closed args schema, or a clarifying reply. validate_call still checks every call."""
    variants = [_closed({"tool": {"const": t["name"]}, "args": t["parameters"]}, ["tool", "args"]) for t in model_tools()]
    return {"oneOf": [
        _closed({"calls": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"oneOf": variants}}}, ["calls"]),
        _closed({"reply": {"type": "string"}}, ["reply"]),
    ]}
