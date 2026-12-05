"""Web dashboard (flag web_ui, default off): pure-Python cores; the ROS side is humanoid_brain/web_node.py."""
from __future__ import annotations

import sqlite3
from pathlib import Path


def library_list(path) -> list[dict]:
    """Teach library rows, opened READ-ONLY (the brain node owns the database); a missing file -> []."""
    p = Path(path)
    if not p.exists():
        return []
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT name, duration, n_frames, source FROM clips ORDER BY created, id").fetchall()
    finally:
        con.close()
    return [{"name": r[0], "duration": r[1], "n_frames": r[2], "source": r[3]} for r in rows]
