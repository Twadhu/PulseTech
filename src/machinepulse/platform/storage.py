"""P8 SQLite equipment knowledge and audit storage."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path


class MachinePulseStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS equipment (
                equipment_id TEXT PRIMARY KEY,
                equipment_type TEXT NOT NULL,
                profile_json TEXT NOT NULL,
                created_ns INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                equipment_id TEXT NOT NULL,
                timestamp_ns INTEGER NOT NULL,
                sensor_id TEXT NOT NULL,
                value REAL,
                unit TEXT,
                quality REAL,
                provenance TEXT
            );
            CREATE TABLE IF NOT EXISTS diagnostics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                equipment_id TEXT NOT NULL,
                timestamp_ns INTEGER NOT NULL,
                result_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS maintenance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                equipment_id TEXT NOT NULL,
                timestamp_ns INTEGER NOT NULL,
                record_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_versions (
                name TEXT NOT NULL,
                version TEXT NOT NULL,
                kind TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                PRIMARY KEY (name, version)
            );
            CREATE TABLE IF NOT EXISTS audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_ns INTEGER NOT NULL,
                action TEXT NOT NULL,
                details_json TEXT NOT NULL
            );
            """
        )
        self.connection.commit()

    def register_equipment(self, equipment_id: str, equipment_type: str, profile: dict) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO equipment VALUES (?, ?, ?, strftime('%s','now') * 1000000000)",
                (equipment_id, equipment_type, json.dumps(profile, sort_keys=True)),
            )

    def record_observation(self, equipment_id: str, timestamp_ns: int, sensor_id: str,
                           value: float | None, unit: str, quality: float, provenance: str) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO observations(equipment_id,timestamp_ns,sensor_id,value,unit,quality,provenance) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (equipment_id, timestamp_ns, sensor_id, value, unit, quality, provenance),
            )

    def record_diagnostic(self, equipment_id: str, timestamp_ns: int, result: dict) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO diagnostics(equipment_id,timestamp_ns,result_json) VALUES (?, ?, ?)",
                (equipment_id, timestamp_ns, json.dumps(result, sort_keys=True)),
            )

    def record_maintenance(self, equipment_id: str, timestamp_ns: int, record: dict) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO maintenance(equipment_id,timestamp_ns,record_json) VALUES (?, ?, ?)",
                (equipment_id, timestamp_ns, json.dumps(record, sort_keys=True)),
            )

    def close(self) -> None:
        self.connection.close()
