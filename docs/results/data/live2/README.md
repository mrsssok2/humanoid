# Live session 2 (2026-11-28, ~19:44–19:53 IST): hand grip + KINEMATIC walking; NO labelled test was run

- **Waiting for the lock.** `scripts/live_walk_session.sh` waited 27 min for the shared GPU lock, which was held by `gurdy4:rl_dev_run`.
- **First frames had no anchor.** The Gazebo GUI and stack were up at ~19:45. The first frames from Windows had no image anchor (`has_anchor` false): an older `body_cam.py` was running. Walking stayed in calibrating / lost.
- **After the update, walking ran unlabelled.** With the updated sender, walking calibrated and became active. The base then drove **4.37 m forward, 0.06 m sideways**. No labelled window (`live_walk_capture.py`) was running, so the operator's movement is unknown: this is an observation, not a result.
- **Session ended early.** It was stopped when the next feature was requested. Container removed, lock released.
