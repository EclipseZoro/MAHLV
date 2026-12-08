"""Unit tests for structured JSONL DecisionLogger (FR11)."""

from __future__ import annotations

import json
from pathlib import Path

from mahlv.core.logger import DecisionLogger
from mahlv.core.models import DecisionType, SignalScores


def test_decision_logger_writes_valid_jsonl(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "decisions.jsonl"
    logger = DecisionLogger(log_file)

    record = logger.log_decision(
        timestamp=120.5,
        mac="aa:bb:cc:00:00:01",
        old_loc=("rsu1", 1),
        new_loc=("rsu2", 2),
        signals=SignalScores(0.0, 0.0, 0.2, 0.0, 0.0),
        score=0.04,
        tau_low=0.2,
        tau_high=0.4,
        decision=DecisionType.ACCEPT,
        latency_ms=0.1234,
    )

    assert len(logger.records) == 1
    assert record["decision"] == "ACCEPT"
    assert log_file.is_file()

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["mac"] == "aa:bb:cc:00:00:01"
    assert parsed["old_loc"] == {"rsu_id": "rsu1", "port": 1}
    assert parsed["new_loc"] == {"rsu_id": "rsu2", "port": 2}
    assert parsed["S"] == 0.04
    assert parsed["tau_low"] == 0.2
    assert parsed["tau_high"] == 0.4
