"""Structured JSONL decision logger for MAHLV (FR11)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mahlv.core.models import DecisionType, SignalScores


class DecisionLogger:
    """Appends structured JSONL records for every migration verification decision."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self._path = Path(log_path) if log_path is not None else None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[dict[str, Any]] = []

    @property
    def records(self) -> list[dict[str, Any]]:
        """In-memory list of logged decision dictionaries."""
        return self._records

    def log_decision(
        self,
        *,
        timestamp: float,
        mac: str,
        old_loc: tuple[str, int],
        new_loc: tuple[str, int],
        signals: SignalScores,
        score: float,
        tau_low: float,
        tau_high: float,
        decision: DecisionType,
        latency_ms: float,
    ) -> dict[str, Any]:
        """Serialize and record a single verification decision."""
        record: dict[str, Any] = {
            "timestamp": timestamp,
            "mac": mac,
            "old_loc": {"rsu_id": old_loc[0], "port": old_loc[1]},
            "new_loc": {"rsu_id": new_loc[0], "port": new_loc[1]},
            "r1": signals.r1,
            "r2": signals.r2,
            "r3": signals.r3,
            "r4": signals.r4,
            "r5": signals.r5,
            "S": score,
            "tau_low": tau_low,
            "tau_high": tau_high,
            "decision": decision.value,
            "latency_ms": round(latency_ms, 4),
        }
        self._records.append(record)
        if self._path is not None:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        return record
