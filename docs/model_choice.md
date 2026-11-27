# Humanoid model choice

**Recommendation: Unitree G1+ (`g1_pl.urdf`, 31 DoF), with `g1_29dof_rev_1_0` as a drop-in fallback and
`g1_29dof_with_hand_rev_1_0` (Dex3-1 hands) as the source for an optional hand xacro.**

All numbers below were measured today from the URDFs at `unitreerobotics/unitree_ros@24d6307`
(parsed with `xml.etree`; mass = sum of link `<inertial>` masses). Vendor specs are labelled as such.

| model (file) | movable joints | layout | URDF mass | meshes (STL) | collisions | neck | wrist | hands |
|---|---|---|---|---|---|---|---|---|
| **G1+** `g1_pl.urdf` | **31** | 12 leg, 3 waist, 14 arm (7/arm), **2 neck** | 35.3 kg | 37 files, 21.5 MB | 28 mesh, 8 sphere, 2 cyl | **pitch + yaw** | 3 DoF | rubber fist (fixed) |
| G1 `g1_29dof_rev_1_0.urdf` | 29 | 12 leg, 3 waist, 14 arm | 33.3 kg | 35 files | mostly mesh | none | 3 DoF | rubber fist |
| G1 + Dex3 `g1_29dof_with_hand_rev_1_0.urdf` | 43 | + 7/hand (thumb 3, index 2, middle 2) | 34.4 kg | 49 files, 31.5 MB | 38 mesh | none | 3 DoF | Dex3-1, 3 fingers |
| G1 `g1_23dof_rev_1_0.urdf` | 23 | 12 leg, 1 waist, 10 arm (5/arm) | 32.1 kg | 27 files | mesh | none | 1 DoF | none |
| H1 `h1.urdf` | 19 | 10 leg (5/leg), 1 torso, 8 arm (4/arm) | 59.3 kg | 21 files, 17.3 MB | primitives only | none | **none** | none |
| H1-2 `h1_2.urdf` | 51 (39 actuated, 12 mimic) | 12 leg, 1 torso, 14 arm, Inspire hands | 67.4 kg | 54 files, 39.4 MB | 46 mesh | none | 3 DoF | Inspire, 6 actuated/hand |

Common to all: **BSD-3-Clause** (Unitree Robotics), so meshes may be redistributed with the notice.
We still don't commit them (111 MB for every G1 variant). `scripts/fetch_meshes.sh` pins the commit.
None of them ships `<gazebo>` or `<ros2_control>` tags, so every option needs the same Gazebo Harmonic
work (see plan stage 1). G1 mesh paths are relative (`meshes/x.STL`) and need rewriting to
`package://humanoid_description/meshes/`. Unitree also ships MJCF (`g1_pl.xml`, `g1_29dof_rev_1_0.xml`)
for the MuJoCo RL stage. Both are copied to `src/humanoid_description/mjcf/upstream/`.

## Why G1+
1. **It has a head that can copy the user.** G1+ is the only option here with an actuated neck
   (pitch −0.44…+0.63 rad, yaw ±2.0 rad). Camera mode and "look at the red box" both need it. On
   every other model, head motion would have to be faked by turning the waist.
2. **The arms match MediaPipe.** Seven DoF per arm (3 shoulder, elbow, 3 wrist) plus a 3-DoF waist
   cover everything Pose landmarks can express. H1 has 4-DoF arms with no wrist, so "wave" and
   "point" would lose the hand orientation.
3. **Light, small, and well-trodden.** It weighs 35 kg and stands about 1.3 m tall (vendor spec), so it
   is gentler for balance and contact than H1/H1-2 (59–67 kg in URDF). The G1 29-DoF kinematics are
   the most common target in open humanoid RL and retargeting work, and the G1+ arms/waist/legs
   match that model. Arm joint limits and axes are identical. The shoulder mount moved 7 mm outward and
   14 mm up, and the wrist-yaw link offset grew from 46 to 51 mm. Tools built for the 29-DoF G1 should
   therefore transfer; RL policies need re-checking because the upper body is 2 kg heavier.
4. **Hands are a clean add-on.** Dex3-1 attaches at `wrist_yaw_link` (the `*_hand_palm_joint` offset is
   in the with-hand URDF). It can go behind a default-off xacro arg (`with_hands:=false`), so the base
   model stays light for Gazebo.

## Costs and caveats (honest)
- **G1+ is new** (upstream README dates it 2026-09-23). Community assets, policies and MuJoCo Menagerie
  models target the 29-DoF G1, not G1+. If neck support turns out to be a burden, fall back to
  `g1_29dof_rev_1_0`. The retargeter already handles it: the neck output disappears and
  `test_model_without_neck` covers this case.
- **Mesh collisions** (28 on G1+) will be slow in Gazebo and noisy for contacts. Plan stage 1 replaces
  them with capsules/boxes in our xacro.
- **Zero pose has the elbow bent ~80°.** The G1 elbow is +π/2 when straight. Link offsets put the
  segments 79.4° apart at q=0 (found by a held-out test, see git log). Any "textbook" joint mapping
  is wrong, which is why the retargeter does IK on the real chain.
- The URDF masses (35 kg G1+, 59 kg H1) differ from some vendor brochure numbers. We trust the URDF
  for simulation and treat brochure numbers as approximate.

## Not chosen / not evaluated in depth today
Other open humanoids (e.g. Booster T1, Berkeley Humanoid Lite, ToddlerBot, Fourier GR-1) were not
cloned or measured today. None of them was obviously better on the deciding criterion (actuated neck +
7-DoF arms + permissive licence + ROS ecosystem). Treat this as unverified and revisit only if the G1+
blocks us.
