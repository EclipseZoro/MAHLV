"""Tests for MAHLV Milestone 1 CLI simulation demo."""

from __future__ import annotations

from pathlib import Path

from mahlv.cli_demo import main, run_demo
from mahlv.core.models import DecisionType


def test_run_demo_scenarios(tmp_path: Path) -> None:
    log_file = tmp_path / "demo.jsonl"
    results = dict(run_demo(log_path=log_file))

    assert results["S1:mig"].decision == DecisionType.ACCEPT
    assert results["S2:mig"].decision == DecisionType.RECHECK
    assert results["S2:rec"].decision == DecisionType.ACCEPT
    assert results["S3:atk"].decision == DecisionType.REJECT
    assert log_file.is_file()
    assert len(log_file.read_text(encoding="utf-8").strip().splitlines()) == 4


def test_cli_main_exits_zero(tmp_path: Path) -> None:
    log_file = tmp_path / "cli.jsonl"
    exit_code = main(["--log-path", str(log_file)])
    assert exit_code == 0
    assert log_file.is_file()
