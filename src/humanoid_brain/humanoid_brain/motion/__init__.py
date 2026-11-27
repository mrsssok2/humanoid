"""Motion clips, exact voice-edit ops, teach-mode recorder and SQLite library (pure Python + numpy)."""
from humanoid_common.clip import Clip
from .library import ClipExists, ClipInfo, ClipNotFound, InvalidName, MotionLibrary, normalize_name
from .ops import (GROUPS, Amplitude, EditStack, Loop, Mask, Mirror, Op, Reverse, Speed, Trim, blend,
                  joints_in_groups, mirror_name, mirror_sign, op_from_dict, sequence)
from .recorder import ClipRecorder

__all__ = ["Amplitude", "Clip", "ClipExists", "ClipInfo", "ClipNotFound", "ClipRecorder", "EditStack", "GROUPS",
           "InvalidName", "Loop", "Mask", "Mirror", "MotionLibrary", "Op", "Reverse", "Speed", "Trim", "blend",
           "joints_in_groups", "mirror_name", "mirror_sign", "normalize_name", "op_from_dict", "sequence"]
