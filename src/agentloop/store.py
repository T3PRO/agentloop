"""The event log. It is the only state of a run: everything else is computed from it."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

Kind = Literal["started", "model", "asked", "decided", "calling", "called", "finished"]


class RunBusy(RuntimeError):
    """Another process moved this run forward at the same time."""


@dataclass(frozen=True)
class Event:
    number: int
    kind: Kind
    data: dict[str, Any]
    at: str = ""


class Store:
    """Events in SQLite. The primary key (run, number) lets only one process take each step."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        self._db.executescript(
            "PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL;"
            "CREATE TABLE IF NOT EXISTS event (run TEXT, number INTEGER, kind TEXT NOT NULL,"
            " data TEXT NOT NULL, at TEXT NOT NULL, PRIMARY KEY (run, number)) WITHOUT ROWID;"
        )

    def append(self, run: str, number: int, kind: Kind, data: dict[str, Any]) -> Event:
        event = Event(number, kind, data, datetime.now(UTC).isoformat(timespec="milliseconds"))
        try:
            with self._lock:
                self._db.execute(
                    "INSERT INTO event (run, number, kind, data, at) VALUES (?, ?, ?, ?, ?)",
                    (run, number, kind, json.dumps(data), event.at),
                )
        except sqlite3.IntegrityError as error:
            raise RunBusy(f"run {run} was changed by another process") from error
        return event

    def read(self, run: str) -> list[Event]:
        with self._lock:
            rows = self._db.execute(
                "SELECT number, kind, data, at FROM event WHERE run = ? ORDER BY number", (run,)
            ).fetchall()
        return [Event(number, kind, json.loads(data), at) for number, kind, data, at in rows]

    def load(self, run: str, events: Iterable[Event]) -> None:
        for event in events:
            self.append(run, event.number, event.kind, event.data)

    def runs(self) -> list[tuple[str, str]]:
        with self._lock:
            return self._db.execute(
                "SELECT run, min(at) FROM event GROUP BY run ORDER BY 2 DESC"
            ).fetchall()
