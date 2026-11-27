"""Moved to `humanoid_common.paths` (so packages need not depend on each other); this name is kept as an alias."""
import sys

import humanoid_common.paths as _m

sys.modules[__name__] = _m
