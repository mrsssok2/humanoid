"""Feature flags (CLAUDE.md rule 3): every feature is default-off.

Pure Python; usable from launch files and from host tests.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = REPO_ROOT / "config" / "features.yaml"


def load_flags(path: str | os.PathLike | None = None, overrides: dict | None = None) -> dict[str, bool]:
    """Load flags; `HUMANOID_FLAGS` env var may point to a local override file.

    Unknown keys in overrides raise, so a typo can never silently enable nothing.
    """
    path = Path(path or os.environ.get("HUMANOID_FLAGS", DEFAULT_PATH))
    with open(path) as f:
        flags = yaml.safe_load(f) or {}
    for k, v in flags.items():
        if not isinstance(v, bool):
            raise ValueError(f"flag {k!r} must be a bool, got {v!r}")
    for k, v in (overrides or {}).items():
        if k not in flags:
            raise KeyError(f"unknown feature flag {k!r}")
        flags[k] = bool(v)
    return flags


def enabled(name: str, flags: dict[str, bool] | None = None) -> bool:
    flags = load_flags() if flags is None else flags
    if name not in flags:
        raise KeyError(f"unknown feature flag {name!r}")
    return flags[name]
