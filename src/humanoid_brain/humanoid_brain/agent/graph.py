"""Command-mode agent as an explicit state machine (LangGraph-style, like Gurdy 3.0's brain; no dependency):

    route -> plan -> validate -> act (safety + execute + observe) -> respond
    route : stop fast path and unsafe-request refusals, no LLM; teach "done" while recording
    plan  : LLM (constrained JSON via the picker) -> on any failure, the rule router
    act   : per call: feature flag, mode handling, trajectory build, safety filter, mock execution, wait for events
    respond: templates from confirmed results only; `claims` = motions the robot reported finished

Each node is a method returning the next node name; `say()` runs them until "end".
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..motion import ClipExists, EditStack, MotionLibrary, op_from_dict
from ..safety import SafetyFilter
from ..t2m import BUILTIN_MOTIONS, PAST_TENSE, PROGRESSIVE, StubT2M
from . import guard, picker, reconcile, router
from .llm import LLM
from .mock_robot import MockRobot
from .tools import TOOLS, model_tools

SYSTEM = ("You control a humanoid robot (whole body; camera, command, teach and walking modes). Reply with ONE JSON object: {\"calls\": [...]} using only "
          "the given tools, or {\"reply\": \"...\"} to ask a question. Never invent motion names.")
FLAG_FOR = {"play_motion": "command_mode", "edit_motion": "voice_editing", "teach_play": "command_mode",
            "teach_start": "teach_mode", "teach_save": "teach_mode", "teach_list": "teach_mode", "teach_delete": "teach_mode",
            "teach_rename": "teach_mode"}
MODE_FLAG = {"camera": "camera_mode", "teach": "teach_mode", "command": "command_mode"}
_RANK = {"stopped": 6, "failed": 5, "refused": 4, "clarify": 3, "done": 2, "info": 1}


@dataclass
class TurnResult:
    reply: str
    calls: list = field(default_factory=list)
    outcome: str = "done"
    path: str = "none"
    claims: list = field(default_factory=list)
    errors: list = field(default_factory=list)


class _Ctx:
    def __init__(self, agent):
        self.a = agent

    library = property(lambda s: s.a.library)
    t2m = property(lambda s: s.a.t2m)
    recording = property(lambda s: s.a.robot.recorder is not None)
    builtin_names = property(lambda s: {n for n in BUILTIN_MOTIONS} | {n.replace("_", " ") for n in BUILTIN_MOTIONS})
    current_joints = property(lambda s: s.a.edit.current.joint_names if s.a.edit else None)


class Agent:
    def __init__(self, robot: MockRobot, library: MotionLibrary, llm: LLM | None = None, flags: dict | None = None,
                 t2m=None, safety: SafetyFilter | None = None, router_fallback: bool = True):
        self.robot, self.library, self.llm = robot, library, llm
        self.router_fallback = router_fallback    # False = model-only: no rule router in the plan step
        self.flags = {k: bool(v) for k, v in (flags or {}).items()}
        self.t2m = t2m or StubT2M()
        self.safety = safety or SafetyFilter()
        self.ctx = _Ctx(self)
        self.edit: EditStack | None = None        # last played motion + its edits
        self.edit_label = ""
        self.edit_motion_key = ""
        self.pending_name: str | None = None
        self.log: list[dict] = []

    # ------------------------------------------------------------------ graph
    def say(self, text: str, wait: bool = True) -> TurnResult:
        st = {"text": text, "wait": wait, "res": TurnResult(reply="")}
        node = "route"
        while node != "end":
            node = getattr(self, f"_n_{node}")(st)
        self.log.append({"text": text, "path": st["res"].path, "calls": st["res"].calls, "outcome": st["res"].outcome,
                         "reply": st["res"].reply})
        return st["res"]

    def _n_route(self, st):
        res, text = st["res"], st["text"]
        if guard.is_stop(text):
            res.path, res.calls = "stop", [{"tool": "stop", "args": {}}]
            st["calls"] = res.calls
            return "act"
        bad = guard.unsafe_request(text)
        if bad:
            res.path, res.outcome, res.reply = "refuse", "refused", bad[1]
            res.errors = [f"unsafe:{bad[0]}"]
            return "end"
        if self.robot.recorder is not None:
            r = router.route(text, self.ctx)
            if r and r[0]["tool"] == "teach_save":
                res.path, st["candidate"] = "router", r
                return "validate"
        return "plan"

    def _n_plan(self, st):
        res = st["res"]
        if self.llm is not None:
            try:
                raw = self.llm.plan(SYSTEM, self._state_text(), model_tools(), st["text"])
                pk = picker.pick(raw, self.ctx)
                if pk.ok and pk.calls:
                    res.path = "llm"
                    if not self.router_fallback:       # model-only measurement: the model's plan as it is
                        st["calls"] = pk.calls
                        return "act"
                    calls, notes = reconcile.reconcile(st["text"], pk.calls, router.route(st["text"], self.ctx),
                                                       self.edit is not None)
                    res.errors += [f"reconciled: {n}" for n in notes]       # INC-0044
                    st["candidate"] = calls
                    return "validate"
                if pk.ok and pk.reply:
                    res.path, res.outcome, res.reply = "llm", "clarify", pk.reply
                    return "end"
                res.errors += [f"llm: {e}" for e in pk.errors]
            except Exception as e:        # LLM down / broken: never fatal, fall back
                res.errors.append(f"llm unavailable: {type(e).__name__}: {e}")
        r = router.route(st["text"], self.ctx) if (self.router_fallback or self.llm is None) else None
        if r is None:
            res.path, res.outcome = ("llm" if res.errors else "none"), "clarify"
            invalid = [e for e in res.errors if e.startswith("llm: call")]
            if invalid:   # the model proposed something we rejected: say what, don't pretend we misheard
                res.reply = f"I can't do that: the plan failed my checks ({invalid[0].split(': ', 2)[-1]})."
                return "end"
            res.reply = ("Sorry, I didn't get that. I can wave, clap, bow, point, raise my arms or dance, edit the "
                         "last move (faster, bigger, mirror it, only the left arm), learn a move, or switch to camera mode.")
            return "end"
        res.path, st["candidate"] = "router", r
        return "validate"

    def _n_validate(self, st):
        res = st["res"]
        calls = []
        for c in st["candidate"]:
            v, errs = picker.validate_call(c, self.ctx)
            if errs:
                res.errors += errs
                res.outcome = "clarify"
                res.reply = self._clarify_text(c, errs)
                return "end"
            calls.append(v)
        st["calls"] = calls
        return "act"

    def _n_act(self, st):
        res = st["res"]
        parts, outcomes = [], []
        for c in st["calls"]:
            out, text, claim = self._run(c, st["wait"])
            res.calls.append(c) if c not in res.calls else None
            outcomes.append(out)
            parts.append(text)
            if claim:
                res.claims.append(claim)
            if out in ("failed", "refused", "stopped", "clarify"):
                break
        res.outcome = max(outcomes, key=lambda o: _RANK[o]) if outcomes else "done"
        res.reply = " ".join(p for p in parts if p)
        return "end"

    # ------------------------------------------------------------------ tools
    def _flag_off(self, tool, args):
        if tool == "walk_mode":
            ok = self.flags.get("camera_walk_kinematic", False) or self.flags.get("camera_full_body", False)
            return None if ok else "camera_walk_kinematic / camera_full_body"
        flag = MODE_FLAG.get(args.get("mode")) if tool == "switch_mode" else FLAG_FOR.get(tool)
        return flag if flag and not self.flags.get(flag, False) else None

    def _run(self, call, wait):
        tool, args = call["tool"], call["args"]
        if tool == "stop":
            was = self.robot.running
            self.robot.stop()
            self.pending_name = None
            return "stopped", "Stopped." if was else "Stopped (I wasn't moving).", None
        off = self._flag_off(tool, args)
        if off:
            return "refused", f"That feature is switched off ({off} flag in config/features.yaml).", None
        return getattr(self, f"_t_{tool}")(args, wait)

    def _ensure_command_mode(self):
        if self.robot.recorder is not None:
            return "I'm recording a move: say 'done' to save it or 'stop' to cancel."
        if self.robot.mode != "command":
            self.robot.set_mode("command")
            if self.robot.mode != "command":
                return "NOCONFIRM"
            return "Switched to command mode."
        return ""

    def _t_play_motion(self, args, wait):
        if "name" in args and self.library.exists(args["name"]):
            return self._t_teach_play(args, wait)
        text = args.get("description") or args["name"]
        r = self.t2m.generate(text)
        if r is None:
            return "clarify", (f"I don't know how to do '{text}' yet. You can teach me: say 'learn this move and "
                               f"call it ...'."), None
        label = r.motion + (" (left)" if r.mirrored else "")
        self.edit, self.edit_label, self.edit_motion_key = EditStack(r.clip), label, r.motion
        return self._execute(r.clip, r.motion, label, r.motion, wait)

    def _t_teach_play(self, args, wait):
        clip = self.library.load(args["name"])
        self.edit, self.edit_label, self.edit_motion_key = EditStack(clip), f"'{args['name']}'", args["name"]
        return self._execute(clip, args["name"], f"'{args['name']}'", args["name"], wait)

    def _t_edit_motion(self, args, wait):
        if self.edit is None:
            return "clarify", "There's no motion to change yet. Ask me to do something first.", None
        op = args["op"]
        try:
            if op == "undo":
                self.edit.undo()
            elif op != "replay":
                self.edit.push(op_from_dict({"op": op, **args["args"]}))
        except (IndexError, ValueError) as e:
            return "clarify", f"I can't do that edit: {e}.", None
        desc = ", ".join(_op_words(o.to_dict()) for o in self.edit.ops) or "as before"
        label = f"{self.edit_label} ({desc})"
        return self._execute(self.edit.current, self.edit_motion_key, label, self.edit_motion_key, wait,
                             undo_on_refuse=op not in ("undo", "replay"))

    def _execute(self, clip, name, label, key, wait, undo_on_refuse=False):
        note = self._ensure_command_mode()
        if note.startswith("I'm recording"):
            return "clarify", note, None
        if note == "NOCONFIRM":
            return "failed", "I couldn't switch to command mode: the mode manager didn't confirm.", None
        traj, v = self._prepare(clip)
        if not v.ok:
            if undo_on_refuse and self.edit and self.edit.ops:
                self.edit.undo()          # keep the last safe version as the base for the next edit
            why = v.reason.replace("_joint", "").replace("_", " ")
            return "refused", f"{note} I won't do that: {why} ({v.rule.replace('_', ' ')}).".strip(), None
        if self.robot.running:
            self.robot.stop()
        self.robot.execute(traj, clip, name, label)
        task = self.robot.executed[-1]
        prog = PROGRESSIVE.get(key, f"playing {label}")
        if not wait:
            return "done", f"{note} Now {prog}.".strip(), None
        self.robot.run_until_idle()
        if task["status"] == "done":
            past = PAST_TENSE.get(key, "played")
            what = "" if key in PAST_TENSE else f" {label}"
            extra = f" ({label.split('(', 1)[1]}" if "(" in label and key in PAST_TENSE else ""
            return "done", f"{note} I {past}{what}{extra}.".strip(), key
        reason = task["reason"].replace("_", " ")
        if task.get("started", True):
            return "failed", f"{note} I started {prog} but had to stop: {reason}.".strip(), None
        return "failed", f"{note} I couldn't do it: {reason}.".strip(), None

    def _prepare(self, clip):
        """Upper body through the safety filter (approach from the current pose); a full-body clip's legs / base are
        checked with check_full_body and appended, held at their first frame during the approach."""
        from humanoid_safety.full_body_clip import UPPER_BODY_JOINTS, check_full_body, split
        import numpy as np
        upper, legs, base = split(clip)
        if legs is None and base is None:
            return self.safety.prepare(clip, start=self.robot.joints)
        v = check_full_body(clip)
        if not v.ok:
            return None, v
        tu, v = self.safety.prepare(upper, start=self.robot.joints)
        if not v.ok:
            return None, v
        shift = tu.duration - clip.duration
        extra = [p for p in (legs, base) if p is not None]
        names = list(tu.joint_names) + [n for p in extra for n in p.joint_names]
        cols = [np.column_stack([np.interp(np.maximum(tu.times - shift, 0.0), p.times, p.positions[:, j])
                                 for j in range(len(p.joint_names))]) for p in extra]
        from ..motion import Clip as _Clip
        return _Clip(names, tu.times, np.column_stack([tu.positions] + cols), tu.meta), v

    def _t_switch_mode(self, args, wait):
        if self.robot.running:
            self.robot.stop()
        if args["mode"] == "teach":
            return self._t_teach_start({}, wait)
        self.robot.recorder = None
        self.robot.set_mode(args["mode"])
        if self.robot.mode != args["mode"]:
            return "failed", f"I asked to switch to {args['mode']}, but the mode manager didn't confirm.", None
        what = {"camera": "I'll copy your movements now.", "command": "I'm listening for commands."}[args["mode"]]
        return "done", f"{args['mode'].capitalize()} mode. {what}", None

    def _t_teach_start(self, args, wait):
        if self.robot.running:
            self.robot.stop()
        self.robot.set_mode("teach")
        if self.robot.mode != "teach":
            return "failed", "I couldn't start recording: the mode manager didn't confirm teach mode.", None
        self.robot.start_recording()
        self.pending_name = args.get("name")
        tail = f" I'll save it as '{self.pending_name}'." if self.pending_name else ""
        return "done", f"Recording. Show me the move and say 'done' when you're finished.{tail}", None

    def _t_teach_save(self, args, wait):
        rec = self.robot.recorder
        name = args.get("name") or self.pending_name
        if rec is None:
            return "clarify", "I'm not recording anything. Say 'learn this move' first.", None
        if not name:
            return "clarify", "What should I call it? Say 'call it ...'.", None
        from humanoid_safety.full_body_clip import check_full_body
        from ..motion.teach import process_recording
        try:
            raw = bool(getattr(self.robot, "raw_legs", False))     # raw legs recorded: nothing to undo
            clip = process_recording(rec.to_clip(meta={"source": "teach"}), leg_tau_s=0.0 if raw else None)
        except ValueError:
            return "clarify", "I didn't see enough of the move to save it (no motion). Try again.", None
        if self.library.exists(name):
            return "clarify", f"I already know a move called '{name}'. Delete it first or pick another name.", None
        v = check_full_body(clip)
        slowed = 1.0
        while not v.ok and v.rule == "speed" and slowed < 4.0:       # only speed caps broken: slow it down, never refuse
            slowed *= 1.15
            clip = clip.replace(times=clip.times * 1.15)
            v = check_full_body(clip)
        if not v.ok:
            self.robot.recorder, self.pending_name = None, None
            self.robot.set_mode("command")
            why = v.reason.replace("_joint", "").replace("_", " ")
            return "refused", f"I won't save '{name}': {why} ({v.rule.replace('_', ' ')}). Nothing was saved.", None
        try:
            self.library.save(name, clip, source="teach")
        except ClipExists:
            return "clarify", f"I already know a move called '{name}'. Delete it first or pick another name.", None
        self.robot.recorder, self.pending_name = None, None
        self.robot.set_mode("command")
        a, b = clip.meta["trimmed_s"]
        slow = f"; slowed to {100 / slowed:.0f} % to stay under the speed limits" if slowed > 1.0 else ""
        return "done", (f"Saved '{name}' ({clip.duration:.1f} s; trimmed {a:.1f} s still at the start, {b:.1f} s at the end"
                        f"{slow})."), None

    def _t_teach_list(self, args, wait):
        names = [i.name for i in self.library.list()]
        builtin = ", ".join(n.replace("_", " ") for n in BUILTIN_MOTIONS)
        mine = ", ".join(f"'{n}'" for n in names) if names else "none yet"
        return "info", f"Built-in: {builtin}. Your moves: {mine}.", None

    def _t_walk_mode(self, args, wait):
        on = bool(args["on"])
        if not self.robot.set_walk(on):
            return "failed", f"I asked to turn walking {'on' if on else 'off'}, but the robot didn't confirm.", None
        return "done", "Walking on." if on else "Walking off.", None

    def _t_teach_rename(self, args, wait):
        from ..motion import ClipNotFound, InvalidName
        try:
            new = self.library.rename(args["name"], args["new_name"])
        except ClipExists:
            return "clarify", f"I already know a move called '{args['new_name']}'; '{args['name']}' keeps its name.", None
        except (ClipNotFound, InvalidName, KeyError, ValueError) as e:
            return "clarify", f"I couldn't rename '{args['name']}': {e}.", None
        return "done", f"Renamed '{args['name']}' to '{new}'.", None

    def _t_teach_delete(self, args, wait):
        ok = self.library.delete(args["name"])
        return ("done", f"Deleted '{args['name']}'.", None) if ok else ("clarify", f"No move called '{args['name']}'.", None)

    # ------------------------------------------------------------------ text helpers
    def _state_text(self):
        names = [i.name for i in self.library.list()]
        return (f"mode={self.robot.mode} running={self.robot.running} recording={self.robot.recorder is not None} "
                f"last_motion={self.edit_label or 'none'} library={names} builtin={list(BUILTIN_MOTIONS)}")

    def _clarify_text(self, call, errs):
        e = errs[0]
        if "no saved move" in e or "no motion called" in e:
            names = [i.name for i in self.library.list()]
            return f"I don't have a move called '{call['args'].get('name')}'. " + (
                f"I know: {', '.join(names)}." if names else "You haven't taught me any moves yet.")
        return f"I couldn't do that safely: {e}."


def _op_words(d):
    op = d["op"]
    if op == "speed":
        return f"{d['factor']:g}x speed"
    if op == "amplitude":
        return f"{d['factor']:g}x size"
    if op == "mask":
        return "only " + " and ".join(k.replace("_", " ") for k in d["keep"])
    if op == "loop":
        return f"{d['n']} times"
    return {"mirror": "mirrored", "reverse": "reversed", "trim": "trimmed"}.get(op, op)


def build_agent(llm: LLM | None = None, flags: dict | None = None, library_path: str = ":memory:", robot=None,
                router_fallback: bool = True) -> Agent:
    return Agent(robot or MockRobot(), MotionLibrary(library_path), llm=llm, flags=flags, router_fallback=router_fallback)
