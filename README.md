# Project 5: voice-controlled humanoid (ROS 2 Jazzy + Gazebo Harmonic)

A Unitree G1+ (31 DoF) humanoid in simulation that copies you from a webcam (camera mode), executes
spoken commands through a local LLM and text-to-motion (command mode), learns named moves (teach
mode), and takes voice edits ("faster", "only the left hand"). Every motion goes through one
safety filter. See [docs/plan.md](docs/plan.md) and [docs/model_choice.md](docs/model_choice.md).
Project rules: [CLAUDE.md](CLAUDE.md).

## Status
Prep only. The retargeting core (`src/humanoid_teleop/humanoid_teleop/retarget`) is implemented and
host-tested on synthetic poses. Nothing has been built with colcon or run in Gazebo yet.

## Host quick start (no ROS / GPU)
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-host.txt
.venv/bin/python -m pytest                       # 104 tests
.venv/bin/python scripts/retarget_report.py      # accuracy on synthetic poses
scripts/fetch_meshes.sh                          # G1 meshes (BSD-3), ~111 MB, git-ignored
```

```python
from humanoid_teleop.retarget import Retargeter, RetargetConfig
rt = Retargeter(RetargetConfig("src/humanoid_description/urdf/upstream/g1_pl.urdf", mirror=False))
res = rt.retarget(world_landmarks_33x3, visibility=vis_33, t=timestamp_s)   # MediaPipe world landmarks
res.joints      # {"left_shoulder_pitch_joint": ..., "waist_yaw_joint": ..., "neck_yaw_joint": ...}
res.valid       # per chain: False -> that chain held its last value (occluded / NaN)
```

## Third-party
Unitree G1 URDF/MJCF/meshes: BSD-3-Clause, © Unitree Robotics (`src/humanoid_description/urdf/upstream/`).
HumanML3D / AMASS / SMPL-derived models are research-only and are never committed here.
