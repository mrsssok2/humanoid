"""Moved to `humanoid_common.clip` (so packages need not depend on each other); this name is kept as an alias."""
import sys

import humanoid_common.clip as _m

sys.modules[__name__] = _m
