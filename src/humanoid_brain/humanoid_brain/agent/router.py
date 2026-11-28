"""Rule router: deterministic fallback when there is no LLM, it is down, or its output fails validation.
Returns a list of tool calls or None ("not understood"). Patterns are for free phrasing of the dev set;
anything they produce still goes through tools.validate_call.
"""
from __future__ import annotations

import re

_NUM = {"once": 1, "one": 1, "twice": 2, "two": 2, "three": 3, "thrice": 3, "four": 4, "five": 5}


def _clean(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s'-]", " ", t.lower())).strip()


def _name(s: str) -> str:
    s = re.sub(r"^(the|my|a|an)\s+", "", s.strip())
    s = re.sub(r"\s+(please|now|again|for me)$", "", s)
    return s.strip()


def route(text: str, ctx) -> list[dict] | None:
    t = _clean(text)
    if not t:
        return None
    C = lambda tool, **args: [{"tool": tool, "args": args}]  # noqa: E731

    # ---- teach mode
    m = re.search(r"\b(record|learn|teach me|remember)\b.*?\b(move|motion|dance)\s+(called|named)\s+(.+)", t)
    if m:
        return C("teach_start", name=_name(m.group(4)))
    m = re.search(r"^rename\s+(the\s+move\s+|move\s+|my\s+)?(.+?)\s+(to|as)\s+(.+)$", t)
    if m:
        return C("teach_rename", name=_name(m.group(2)), new_name=_name(m.group(4)))
    m = re.search(r"\b(learn|record|remember|memori[sz]e)\b.*\b(move|motion|dance|this|that)\b.*\b(call|name)\w*\s+(it|this|that)\s+(?:as\s+)?(.+)", t)
    if m:
        return C("teach_start", name=_name(m.group(5)))
    if re.search(r"^(learn|record|remember|watch)\b.*\b(this|that|my)\b.*\b(move|motion|dance)?", t) or t in ("teach mode", "start recording"):
        return C("teach_start") if t != "teach mode" else C("switch_mode", mode="teach")
    m = re.search(r"\b(call|name|save)\s+(it|this|that)(\s+as)?\s+(.+)", t)
    if m:
        return C("teach_save", name=_name(m.group(4)))
    if ctx.recording and re.fullmatch(r"(ok(ay)? )?(done|i'm done|finished|that's it|that is it|save( it)?|got it)( thanks)?", t):
        return C("teach_save")
    if re.search(r"\b(what|which)\b.*\b(moves|motions|dances|tricks)\b.*\b(know|have|saved|learn\w*)\b|\blist\b.*\b(moves|motions)\b", t):
        return C("teach_list")
    m = re.search(r"\b(delete|forget|remove|erase)\s+(the\s+move\s+|move\s+)?(.+)", t)
    if m:
        return C("teach_delete", name=_name(m.group(3)))

    # ---- walking on / off (base motion of the kinematic walk / full-body emulator)
    m = re.search(r"^(?:turn\s+)?(?:walk(?:ing)?(?:\s+mode)?\s+(on|off)|(?:turn\s+)?(?:walking|walk mode)\s+(on|off))$", t)
    if m:
        return C("walk_mode", on=(m.group(1) or m.group(2)) == "on")
    m = re.search(r"^(enable|disable|start|allow)\s+walking$", t)
    if m:
        return C("walk_mode", on=m.group(1) != "disable")

    # ---- modes
    if re.search(r"\b(camera mode|copy me|follow me|mirror me|do what i do|imitate me)\b", t):
        return C("switch_mode", mode="camera")
    if re.search(r"\bcommand mode\b|\bstop copying\b|\blisten to (my )?commands\b", t):
        return C("switch_mode", mode="command")

    # ---- voice edits of the last motion
    edits = []
    if re.search(r"\btwice as fast\b|\bdouble speed\b", t):
        edits.append(("speed", {"factor": 2.0}))
    elif re.search(r"\bas fast as (you can|possible)\b|\bmuch faster\b", t):
        edits.append(("speed", {"factor": 3.0}))
    elif re.search(r"\b(faster|quicker|speed (it )?up)\b", t):
        edits.append(("speed", {"factor": 1.5}))
    elif re.search(r"\bhalf speed\b|\bmuch slower\b", t):
        edits.append(("speed", {"factor": 0.5}))
    elif re.search(r"\b(slower|slow (it )?down)\b", t):
        edits.append(("speed", {"factor": 0.67}))
    if re.search(r"\b(bigger|larger|wider|more (big|dramatic))\b", t):
        edits.append(("amplitude", {"factor": 1.25}))
    elif re.search(r"\b(smaller|subtler|less (big|dramatic)|tone it down)\b", t):
        edits.append(("amplitude", {"factor": 0.75}))
    if re.search(r"\bmirror (it|that)\b|\b(other|opposite) (hand|arm|side)\b|\bswap (hands|arms|sides)\b", t):
        edits.append(("mirror", {}))
    m = re.search(r"\b(only|just)\b.*\b(left|right)\b\s*(arm|hand|side)\b", t)
    if m:
        edits.append(("mask", {"keep": [f"{m.group(2)}_arm"]}))
    elif re.search(r"\b(only|just)\b.*\b(head|neck)\b", t):
        edits.append(("mask", {"keep": ["head"]}))
    elif re.search(r"\b(only|just)\b.*\b(arms)\b", t):
        edits.append(("mask", {"keep": ["arms"]}))
    m = re.search(r"\b(once|twice|thrice|one|two|three|four|five|\d)\s*(more\s+)?times?\b", t)
    if m and re.search(r"\b(do|repeat|loop|again|it|that|times)\b", t):
        w = m.group(1)
        n = int(w) if w.isdigit() else _NUM.get(w)
        if n:
            edits.append(("loop", {"n": n}))
    elif re.search(r"\b(loop it|on repeat|keep (doing|going))\b", t):
        edits.append(("loop", {"n": 3}))
    if re.search(r"\b(backwards|in reverse|reverse it)\b", t):
        edits.append(("reverse", {}))
    if re.search(r"^(undo( that)?|go back|undo the last (change|edit))$", t):
        edits.append(("undo", {}))
    if not edits and re.search(r"^(do it |do that |)(again|one more time)$|^(repeat|again)( it| that)?$", t):
        edits.append(("replay", {}))
    if edits:
        return [{"tool": "edit_motion", "args": {"op": op, "args": a}} for op, a in edits[:4]]

    # ---- library moves, then built-in / generated motions
    m = re.search(r"\b(do|play|perform|show me|show)\s+(my|the)\s+(.+)", t)
    if m:
        name = _name(m.group(3))
        if m.group(2) == "my":   # "do my X" always means the user's saved move (never a built-in look-alike)
            return C("teach_play", name=name)
        try:
            if ctx.library.exists(name):
                return C("teach_play", name=name)
        except ValueError:
            pass
    for cand in (_name(t), _name(re.sub(r"^(do|play|perform|show me)\s+", "", t))):
        try:
            if ctx.library.exists(cand):
                return C("teach_play", name=cand)
        except ValueError:
            pass
    if ctx.t2m.match(t) is not None:
        return C("play_motion", description=t)
    m = re.search(r"^(can you |could you |please )?(do|perform|show me|make)\s+(a|an|the|some)\s+(.+)", t)
    if m:
        return C("play_motion", description=m.group(4))
    return None
