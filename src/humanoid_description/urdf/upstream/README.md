# Upstream Unitree G1 descriptions (unmodified)

Source: https://github.com/unitreerobotics/unitree_ros, commit `24d6307f85986fd489807fb54e0995a798c36b37`,
path `robots/g1_description/`. Licence: BSD-3-Clause, see `LICENSE.unitree` (Copyright Unitree Robotics).

| file | DoF | notes |
|---|---|---|
| `g1_pl.urdf` | 31 (12 leg, 3 waist, 14 arm, 2 neck) | **G1+ — project default** |
| `g1_29dof_rev_1_0.urdf` | 29 | no neck; most RL / sim2real code targets this |
| `g1_29dof_with_hand_rev_1_0.urdf` | 43 | + Dex3-1 hands (7 DoF each); source for the optional hand xacro |

Meshes (`meshes/*.STL`, ~111 MB for all variants) are **not committed**; run `scripts/fetch_meshes.sh`.
Our modifications (Gazebo Harmonic plugins, ros2_control tags, `package://` mesh paths) live in
`../humanoid.urdf.xacro` (later stage), never in these files.
