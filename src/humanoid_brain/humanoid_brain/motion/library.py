"""Teach-mode motion library: named clips in SQLite (stdlib only + numpy).

Names come from speech ("call this salute"), so they are normalised (trimmed, lower-case, single
spaces) and restricted to letters, digits, space, '-' and '_' (max 64). That rules out paths, SQL
and control characters. Queries are parameterised anyway. Clip data is an .npz blob, loaded with
allow_pickle=False, so a shared .db file can never execute code.
"""
from __future__ import annotations

import json
import re
import functools
import sqlite3
import threading
import time
import unicodedata
from dataclasses import dataclass
from os import PathLike

from humanoid_common.clip import Clip

SCHEMA_VERSION = 1
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9 _-]{0,63}$")


class InvalidName(ValueError):
    pass


class ClipExists(KeyError):
    pass


class ClipNotFound(KeyError):
    pass


def normalize_name(name: str) -> str:
    if not isinstance(name, str) or any(unicodedata.category(ch).startswith("C") for ch in name):
        raise InvalidName(f"invalid clip name {name!r}")
    n = " ".join(name.strip().lower().split())
    if not _NAME_RE.match(n):
        raise InvalidName(f"invalid clip name {name!r} (letters, digits, space, - _; 1-64 chars)")
    return n


@dataclass
class ClipInfo:
    name: str
    duration: float
    n_frames: int
    joint_names: list
    source: str
    ops: list
    base: str | None
    created: float
    updated: float


def _locked(fn):
    @functools.wraps(fn)
    def wrapper(self, *a, **kw):
        with self._lock:
            return fn(self, *a, **kw)
    return wrapper


class MotionLibrary:
    """SQLite clip library. Usable from any thread (brain_node opens it on the main thread and runs agent turns
    on a worker); one connection, every public method serialised by an RLock."""

    def __init__(self, path: str | PathLike):
        self._lock = threading.RLock()
        self.con = sqlite3.connect(str(path), check_same_thread=False)
        with self.con:
            self.con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            self.con.execute("""CREATE TABLE IF NOT EXISTS clips (
                id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, created REAL NOT NULL, updated REAL NOT NULL,
                source TEXT NOT NULL, base TEXT, ops TEXT NOT NULL, meta TEXT NOT NULL, joint_names TEXT NOT NULL,
                n_frames INTEGER NOT NULL, duration REAL NOT NULL, data BLOB NOT NULL)""")
            self.con.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        v = int(self.con.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0])
        if v != SCHEMA_VERSION:
            raise RuntimeError(f"library schema {v} != supported {SCHEMA_VERSION}")

    @_locked
    def close(self):
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @_locked
    def exists(self, name: str) -> bool:
        return self.con.execute("SELECT 1 FROM clips WHERE name=?", (normalize_name(name),)).fetchone() is not None

    @_locked
    def save(self, name: str, clip: Clip, overwrite: bool = False, source: str = "teach",
             ops: list | None = None, base: str | None = None) -> str:
        """Store a clip. `ops`/`base` record an edit history (base clip name + op dicts)."""
        n = normalize_name(name)
        now = time.time()
        row = (now, source, base, json.dumps(ops or []), json.dumps(clip.meta, default=str),
               json.dumps(clip.joint_names), clip.n_frames, clip.duration, clip.to_npz_bytes())
        with self.con:
            cur = self.con.execute("SELECT created FROM clips WHERE name=?", (n,)).fetchone()
            if cur and not overwrite:
                raise ClipExists(n)
            if cur:
                self.con.execute("""UPDATE clips SET updated=?, source=?, base=?, ops=?, meta=?, joint_names=?,
                                    n_frames=?, duration=?, data=? WHERE name=?""", row + (n,))
            else:
                self.con.execute("""INSERT INTO clips (created, updated, source, base, ops, meta, joint_names,
                                    n_frames, duration, data, name) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                                 (now,) + row + (n,))
        return n

    @_locked
    def load(self, name: str) -> Clip:
        n = normalize_name(name)
        r = self.con.execute("SELECT data, meta FROM clips WHERE name=?", (n,)).fetchone()
        if r is None:
            raise ClipNotFound(n)
        return Clip.from_npz_bytes(r[0], meta={**json.loads(r[1]), "name": n})

    @_locked
    def list(self) -> list[ClipInfo]:
        rows = self.con.execute("""SELECT name, duration, n_frames, joint_names, source, ops, base, created, updated
                                   FROM clips ORDER BY created, id""").fetchall()
        return [ClipInfo(r[0], r[1], r[2], json.loads(r[3]), r[4], json.loads(r[5]), r[6], r[7], r[8]) for r in rows]

    @_locked
    def delete(self, name: str) -> bool:
        with self.con:
            return self.con.execute("DELETE FROM clips WHERE name=?", (normalize_name(name),)).rowcount > 0

    @_locked
    def rename(self, old: str, new: str) -> str:
        o, n = normalize_name(old), normalize_name(new)
        with self.con:
            if self.con.execute("SELECT 1 FROM clips WHERE name=?", (o,)).fetchone() is None:
                raise ClipNotFound(o)
            if o != n and self.con.execute("SELECT 1 FROM clips WHERE name=?", (n,)).fetchone():
                raise ClipExists(n)
            self.con.execute("UPDATE clips SET name=?, updated=? WHERE name=?", (n, time.time(), o))
        return n
