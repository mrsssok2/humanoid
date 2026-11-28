# Incident log

One JSON object per line in `incidents.jsonl`, appended whenever a root cause is found (CLAUDE.md rule 9).

| field | meaning |
|---|---|
| `id` | `INC-NNNN` |
| `date` | when the incident happened |
| `robot` | robot / system it happened on |
| `symptom` | what was observed |
| `logs` | paths of logs / traces |
| `root_cause` | the confirmed cause |
| `evidence` | exact log lines / timestamps, or `partial: ...` when the logs are missing or were overwritten |
| `fix_commit` | the commit that fixed it |
| `test_added` | the test that guards it |

Only incidents with a **confirmed** root cause go in.

Backfill 2026-11-28 left these out, because their cause is not confirmed:
- live session 4: Gazebo GUI "Failed to create OpenGL context" (×2);
- legs/sway Gazebo check: `step_right_back_to_stand` 0.036 rad (hypothesis only);
- live session 1: left-hand FAIL, pose vs MediaPipe height not settled;
- live session 2: the base drove 4.37 m forward with no labelled window.
