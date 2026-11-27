"""Default URDF location: the source tree on the host, the installed share dir inside a ROS workspace."""
from pathlib import Path


def _default_urdf() -> Path:
    src = Path(__file__).resolve().parents[2] / "humanoid_description/urdf/upstream/g1_pl.urdf"
    if src.exists():
        return src
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("humanoid_description")) / "urdf/upstream/g1_pl.urdf"
    except Exception:  # noqa: BLE001
        return src


G1PL_URDF = _default_urdf()
