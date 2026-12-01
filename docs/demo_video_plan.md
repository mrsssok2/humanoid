# Demo video plan (2026-12-01; PLAN, nothing recorded)

**Goal:** a 2-3 minute video of what the project actually does, with every claim backed by a test or run log
(CLAUDE.md rules 5 and 8). Nothing appears in the video that is not shown working.

## Rules for every scene
- **Label it.** A caption on screen says which simulator, kinematic or physics, the robot (G1+ or stock G1), and the
  speed (real-time factor, plus "clip slowed to the safety caps" where true).
- **Show the numbers.** Each claim carries its number, with the result file it comes from (a README "Results" line or
  the eval `result.json`). Failures are shown as failures.
- **Make it traceable.** A corner overlay shows the commit hash and the sim time. Every scene is recorded from a
  scripted, seeded run so it can be re-made.
- **No invented capabilities.** Out of the video:
  - voice, since speech-to-text isn't built;
  - an LLM picking motions, since `llm_ollama` is off after a FAIL;
  - real hardware;
  - any stage-2 claim before its DEV and held-out results.
- **Operator video only with the user's explicit OK** for that recording. The default is the MediaPipe skeleton
  overlay, with no camera image.

## Scenes (each depends on the listed result existing)

| # | Scene | Shows | Depends on | Caption must say |
|---|---|---|---|---|
| 1 | Title + honesty card | what is sim, what is kinematic, what is learned | none | "simulation only" |
| 2 | Kinematic copy-me in Gazebo | webcam skeleton next to G1+ copying arms / legs / waist | full-body v1 11/11 (Gazebo), v2 mock 7/7 | "kinematic: no physics, nothing balances" |
| 3 | Safety filter | stop wins over everything; a too-fast motion is slowed; joint limits held | safety tests + Gazebo teach runs | measured numbers from the runs |
| 4 | Stage-1 learned walking (MuJoCo, physics on) | walk / turn / side-step while the arms move | v4a DEV (+ held-out, once run tonight) | DEV / held-out verdicts incl. **wz FAIL 0.225 vs 0.20** and the turn dead zone |
| 5 | Stage-2 imitation (MuJoCo) | walk, wave, squat, dance from held-out CMU clips | stage-2 DEV PASS + held-out result | "clips slowed to the safety caps"; per-category completion |
| 6 | Live copy-me with physics | the operator moves, the robot follows and balances | `docs/gazebo_policy_plan.md` steps 4-5 passed | "physics: MuJoCo, rendering: Gazebo" (L1), latency, falls |
| 7 | Limits / what is next | known failures and next steps | none | honest list |

Scenes 5 and 6 are recorded only if their results exist. Otherwise the video ends after scene 4 with "next" on
screen.

## How it is recorded
- **MuJoCo scenes:** offscreen renders from scripted replays (a fixed seed, the eval's own episodes), 1080p at 30 fps.
  Rendering uses the GPU, so it runs under the shared GPU lock, one scene at a time.
- **Gazebo scenes:** GUI capture of a scripted run (recorded sessions replayed through `scripts/live_record.py`
  playback), RTF shown. These also run under the lock, and never next to another heavy job.
- **Overlays:** commit hash, sim time, RTF and the scene's metric, burned in by a small script (ffmpeg drawtext).
- **Storage:** raw takes and the final video stay out of git (large files). Only a short README link or small GIFs go
  in `docs/media`, with the user's OK.

## Order
1. Script the scene runners (CPU-testable, seeded) and the overlay tool. Test: overlays carry the right commit and
   numbers.
2. Record scenes 1-4 (results available now). Scene 4's held-out numbers come from tonight's run.
3. Scenes 5 and 6 after their results exist.
4. Rough cut, then the user's review. The final cut is published only with the user's OK.
