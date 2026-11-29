"""INC-0044: reconcile a VALID model plan with the rule router's deterministic reading of the same utterance.

The model picks free values where the router has fixed, tested conventions. Only these four rules apply (everything
else of the model plan stays); the agent validates the result again:
  1. edit factors: a model edit whose op the router also parses takes the router's args;
  2. edit vs new motion: router = edit(s) of the last motion, model = a new motion (play_motion) -> router's edits;
  3. "do / play / show my X" -> the user's saved move X (router: teach_play X); untaught -> the validator asks;
  4. names as said: a model name / new_name changed from what the user said -> the user's form.
"""
from __future__ import annotations

import re

_MY = re.compile(r"\b(do|play|perform|show me|show)\s+my\s+\S", re.I)


def _said(name: str, text: str) -> str:
    """The user's form of a name the model may have rewritten (victory_dance -> victory dance)."""
    low = " ".join(text.lower().split())
    if name.lower() in low:
        return name
    spaced = re.sub(r"[_\-]+", " ", name).strip()
    return spaced if spaced.lower() in low else name


def reconcile(text: str, model_calls: list, router_calls: list | None, has_last_motion: bool) -> tuple[list, list]:
    """-> (calls, notes). Calls are unvalidated (the agent validates them again)."""
    notes = []
    rc = router_calls or []
    if _MY.search(text) and rc and rc[0]["tool"] == "teach_play":                         # rule 3
        if [c["tool"] for c in model_calls] != ["teach_play"] or \
                model_calls[0]["args"].get("name") != rc[0]["args"]["name"]:
            notes.append("my-move: the user's saved move")
            return [dict(rc[0])], notes
    router_edits = {c["args"]["op"]: c for c in rc if c["tool"] == "edit_motion"}
    if router_edits and has_last_motion and len(router_edits) == len(rc) \
            and any(c["tool"] == "play_motion" for c in model_calls):                      # rule 2
        notes.append("edit of the last motion, not a new motion")
        return [dict(c) for c in rc], notes
    out = []
    for c in model_calls:
        c = {"tool": c["tool"], "args": dict(c["args"])}
        if c["tool"] == "edit_motion" and c["args"]["op"] in router_edits:                # rule 1
            want = router_edits[c["args"]["op"]]["args"]["args"]
            if c["args"].get("args") != want:
                notes.append(f"edit {c['args']['op']}: router convention {want}")
                c["args"]["args"] = dict(want)
        for key in ("name", "new_name"):                                                    # rule 4
            if key in c["args"] and isinstance(c["args"][key], str):
                same = next((r for r in rc if r["tool"] == c["tool"] and key in r["args"]), None)
                said = same["args"][key] if same else _said(c["args"][key], text)
                if said != c["args"][key]:
                    notes.append(f"{key}: '{said}' as said")
                    c["args"][key] = said
        out.append(c)
    return out, notes
