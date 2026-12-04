"""Optimisation #7 - persistent result cache (SQLite).

Caches LLM answers and retrieval results so that re-running the same case (or the same stage of a case) costs
zero API calls. Keys are content hashes of (stage, model, system prompt, prompt), so changing a prompt template or
a retrieved passage automatically invalidates the entry.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class ResultCache:
    def __init__(self, db_path: Path | str | None, enabled: bool = True):
        self.enabled = enabled and db_path is not None
        self.stats = CacheStats()
        self._lock = threading.Lock()
        self._conn = None
        if self.enabled:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self._conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, kind TEXT, value TEXT, "
                               "created REAL, hits INTEGER DEFAULT 0)")
            self._conn.commit()

    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        with self._lock:
            row = self._conn.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
            if row:
                self._conn.execute("UPDATE cache SET hits=hits+1 WHERE key=?", (key,))
                self._conn.commit()
                self.stats.hits += 1
                return json.loads(row[0])
            self.stats.misses += 1
            return None

    def put(self, key: str, value: Any, kind: str = "llm") -> None:
        if not self.enabled:
            return
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO cache (key, kind, value, created, hits) VALUES (?,?,?,?,0)",
                               (key, kind, json.dumps(value), time.time()))
            self._conn.commit()

    def clear(self) -> int:
        if not self.enabled:
            return 0
        with self._lock:
            n = self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            self._conn.execute("DELETE FROM cache")
            self._conn.commit()
            return n

    def size(self) -> int:
        if not self.enabled:
            return 0
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]

    def snapshot(self) -> dict:
        return {"enabled": self.enabled, "entries": self.size(), "hits": self.stats.hits, "misses": self.stats.misses,
                "hit_rate": round(self.stats.hit_rate, 3)}
