"""Tests for Phase 4 Experiments E1-E6 and weight ablation runner."""

from __future__ import annotations

from pathlib import Path

from mahlv.eval.experiments import (
    main,
    run_all_experiments,
    run_e4_delayed_disassoc,
    run_e6_weight_ablation,
)


def test_e4_delayed_disassoc_mahlv_beats_topoguard() -> None:
    rows = {r.variant: r for r in run_e4_delayed_disassoc(seed=42)}
    assert rows["MAHLV"].false_positive_rate == 0.0
    assert rows["MAHLV"].detection_rate == 1.0
    assert rows["B1_TopoGuard"].false_positive_rate > 0.0


def test_e6_weight_ablation_profiles() -> None:
    rows = run_e6_weight_ablation(seed=42)
    assert len(rows) == 8
    by_name = {r.variant: r for r in rows}
    assert by_name["equal_0.20"].detection_rate == 1.0
    assert by_name["equal_0.20"].false_positive_rate == 0.0


def test_run_all_experiments_exports_csv_and_json(tmp_path: Path) -> None:
    rows = run_all_experiments(output_dir=tmp_path, seed=42)
    assert len(rows) > 15
    assert (tmp_path / "experiments_summary.csv").is_file()
    assert (tmp_path / "experiments_summary.json").is_file()
    assert main(["--output-dir", str(tmp_path)]) == 0
