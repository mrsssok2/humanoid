"""Frame helpers shared by the live nodes (pure numpy): one definition of the body-frame gravity on both sides."""
from __future__ import annotations

import numpy as np


def gravity_body(w, x, y, z):
    """World gravity direction [0, 0, -1] in the body frame of orientation quaternion (w, x, y, z)."""
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R.T @ np.array([0.0, 0.0, -1.0])


def quat_from_mat(R):
    """Rotation matrix -> unit quaternion (w, x, y, z) with w >= 0."""
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q
