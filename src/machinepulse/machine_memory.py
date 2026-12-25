"""Persistent, isolated machine memory for P11."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MachineFact:
    machine_id: str
    timestamp_ns: int
    kind: str
    key: str
    value: object
    observed: bool
    source: str


class MachineMemoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS machine_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id TEXT NOT NULL,
                timestamp_ns INTEGER NOT NULL,
                kind TEXT NOT NULL,
                key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                observed INTEGER NOT NULL,
                source TEXT NOT NULL,
                sha256 TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS machine_checkpoints (
                machine_id TEXT PRIMARY KEY,
                checkpoint_sha256 TEXT NOT NULL,
                checkpoint_json TEXT NOT NULL,
                created_ns INTEGER NOT NULL
            );
            """
        )
        self.connection.commit()

    def add_fact(
        self,
        machine_id: str,
        timestamp_ns: int,
        *,
        kind: str,
        key: str,
        value: object,
        observed: bool,
        source: str,
    ) -> str:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(payload).hexdigest()
        with self.connection:
            self.connection.execute(
                "INSERT INTO machine_facts(machine_id,timestamp_ns,kind,key,value_json,observed,source,sha256) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    machine_id,
                    timestamp_ns,
                    kind,
                    key,
                    payload.decode(),
                    int(observed),
                    source,
                    digest,
                ),
            )
        return digest

    def checkpoint(self, machine_id: str) -> dict:
        rows = self.connection.execute(
            "SELECT timestamp_ns,kind,key,value_json,observed,source,sha256 "
            "FROM machine_facts WHERE machine_id=? ORDER BY timestamp_ns,id",
            (machine_id,),
        ).fetchall()
        payload = {
            "machine_id": machine_id,
            "facts": [
                {
                    "timestamp_ns": row["timestamp_ns"],
                    "kind": row["kind"],
                    "key": row["key"],
                    "value": json.loads(row["value_json"]),
                    "observed": bool(row["observed"]),
                    "source": row["source"],
                    "sha256": row["sha256"],
                }
                for row in rows
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO machine_checkpoints VALUES (?, ?, ?, ?)",
                (machine_id, digest, json.dumps(payload, sort_keys=True), time.time_ns()),
            )
        payload["checkpoint_sha256"] = digest
        return payload

    def restore(self, machine_id: str) -> dict:
        row = self.connection.execute(
            "SELECT checkpoint_json,checkpoint_sha256 FROM machine_checkpoints WHERE machine_id=?",
            (machine_id,),
        ).fetchone()
        if row is None:
            raise FileNotFoundError(f"no checkpoint for {machine_id}")
        payload = json.loads(row["checkpoint_json"])
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        if digest != row["checkpoint_sha256"]:
            raise ValueError("machine checkpoint checksum mismatch")
        return payload

    def close(self) -> None:
        self.connection.close()
