"""Joint name lists shared by several packages (pure Python)."""
LEG_JOINTS = tuple(f"{s}_{j}_joint" for s in ("left", "right")
                   for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
