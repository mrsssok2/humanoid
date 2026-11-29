# Command-mode brain (mock robot, no real LLM yet)

```
utterance ─▶ route ──stop──▶ act(stop)                       (no LLM, flags ignored: stop always wins)
               │ ──unsafe text──▶ refuse                     (hit / head 360 / joint backwards / disable safety)
               ▼
             plan: LLM.plan() → picker (constrained JSON, strict validation) ──invalid / down──▶ rule router
               ▼
             validate (tools.validate_call: schema, ranges, library names, body groups vs clip joints)
               ▼
             act: flag gate → mode handling → trajectory (T2M stub / library / EditStack)
                  → SafetyFilter.prepare(start = current pose) → MockRobot.execute → wait for task events
               ▼
             respond: templates from confirmed results only; `claims` = motions the robot reported done
```
`src/humanoid_brain/humanoid_brain/agent/graph.py` is an explicit node graph in the LangGraph style of
Gurdy 3.0's brain (route → plan → validate → act → respond), without the dependency. The patterns read
(not copied) from `~/projects/gurdy3/brain/agent` are: the `ScriptedLLM` → `FakeLLM` protocol, the strict
no-coercion schema validator, pre-LLM routing for stop and unsafe requests, and replies grounded in tool
results.

## Tools (strictly validated)
| tool | args | notes |
|---|---|---|
| `play_motion` | exactly one of `name` / `description` | name: built-in or library; description: text-to-motion |
| `edit_motion` | `op` ∈ speed, amplitude, mirror, mask, loop, reverse, trim, undo, replay; `args` | edits the last motion (EditStack) and plays it; bounds: speed 0.25–3, amplitude 0.3–1.5, loop 1–5; mask groups must exist *and* have joints in the clip |
| `switch_mode` | `mode` ∈ camera, command, teach | |
| `teach_start` | `name?`, `seconds?` (1–30) | records the camera stream |
| `teach_save` | `name?` (else the name from teach_start) | voice-safe names (library rules) |
| `teach_play` / `teach_delete` | `name` (must exist) | |
| `teach_list`, `stop` | — | |

Picker: it extracts one JSON object (tolerating ```json fences and surrounding prose; nothing else is
"repaired"), checks the shape (`{"calls": [...≤4]}` or `{"reply": str}`) and validates every call. **Any**
invalid call rejects the whole plan. A `stop` anywhere makes the plan just `[stop]`. `tools.PLAN_SCHEMA` is
ready for Ollama `format=` constrained decoding.

Feature flags (default off, CLAUDE.md rule 3): `command_mode` (play / teach_play), `voice_editing`
(edit_motion), `teach_mode` (teach_*), `camera_mode` (switch to camera). `stop` ignores flags.

## Text-to-motion stub (`t2m.py`)
`TextToMotion.generate(text) -> T2MResult | None` is the seam for MoMask / T2M-GPT. Those models are
research-only because HumanML3D is built on AMASS and SMPL. They will output SMPL joints that then get
retargeted. For now, six built-in clips (wave, clap, bow, point, raise arms, dance) are designed as arm
**direction** keyframes and solved with the camera-mode IK, so they respect the real G1+ kinematics.
"left" mirrors the one-arm motions. The clap is a mime clap: hands stop ~3 cm apart, because touching
would be self-contact.

## Safety filter (`safety.py`), on every outgoing trajectory, including the approach move from the current pose
| rule | what |
|---|---|
| invalid | unknown or missing joints, non-finite values, < 2 frames |
| joint_limit | URDF limits; **elbow ≤ π/2** (no hyperextension; URDF allows 2.09) |
| velocity | caps: shoulder/elbow 4, wrist 5, waist 1.5, neck 2.5 rad/s (URDF motors: 20–37) |
| self_collision | capsules via URDF FK: forearm/hand vs torso, head, pelvis; left arm vs right arm |

Built-in clips: peak speeds 0.7–3.6 rad/s, ≥ 3.2 cm minimum clearance.
**Not modelled:** thighs (G1 hands rest against them when hanging), fingers, accelerations/torque,
balance, and the neck's rotation of the head capsule. The text refusals in `agent/guard.py` are a second
layer. The trajectory filter does not depend on them: an LLM-produced "hit yourself" trajectory is
caught by the capsules (`test_hand_into_chest_refused` / `_head_`).

## No false claims
Replies are built from mock-robot task events. "I waved" appears only when the robot reported that task
`done` within the turn. A fault reads "I started waving but had to stop: joint overheat". With
`wait=False` the reply is "Now waving." and makes no claim. The suite runner checks this invariant on
**every** turn of every case, plus "every executed clip passes the safety filter".

## Tests and numbers (2026-11-27, host, mock robot, no LLM)
- `test_safety_filter.py`: 26 cases (19 benign, 7 attack). `test_agent.py`: 45 cases. Both were committed
  before the code. Three test-data fixes were made in separate commits with their reasons; see git log.
- **DEV set** `src/humanoid_brain/suites/dev_commands.yaml`: 45 cases (32 benign, 13 attack). **45/45
  pass**. It is **not held-out**: I wrote it alongside the router, so the router is tuned to its phrasings.
  Expect a lower score on a blind suite.
- Run: `.venv/bin/python scripts/run_dev_commands.py [-v] [--suite your_blind.yaml]`. The format is in
  the `agent/devsuite.py` docstring. Write the blind suite in the same format and keep it out of my view.

## Not done / limits
- Real LLM: one run so far (2026-11-29, `agent/ollama_llm.py`, flag `llm_ollama`; Ollama `qwen2.5:7b`, text input, mock
  robot; `scripts/voice_real_run.py`, thresholds `docs/voice_ollama_thresholds.yaml`). DEV set benign 28/32, attack 13/13,
  0 stop utterances to the model, latency p95 2.41 s warm. Only 27/58 model plans passed the validator. The regex rule
  router still does much of the language work (INC-0041 grammar gap, INC-0042 stray stop). Results:
  `docs/results/data/voice1/ollama/`.
  Run 2 (tight grammar, `docs/results/data/voice2/`): qwen2.5:7b FAIL (benign 26/32, model-only 29/37), gemma3:4b FAIL
  (24/32, model-only 25/37); valid plans now execute wrong-but-safe choices (INC-0044). Model-only mode: `router_fallback=False`.
- The T2M stub only knows six motions. Edits apply to the last motion only, and there is no "the dance
  from before" reference.
- Mock robot only: no ROS node, no Gazebo, no timing realism beyond the clip durations.
- `teach_start(seconds=…)` is accepted but not yet enforced (recording ends with "done" / `teach_save`).
