"""Tests for Phase 4 Experiments, 10-seed Section VIII protocol, and POX repeat."""

from __future__ import annotations

from pathlib import Path

from mahlv.eval.experiments import (
    main,
    run_all_experiments,
    run_e4_delayed_disassoc,
    run_e6_weight_ablation,
    run_roc_pr_sweep,
    run_section8_protocol,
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
    assert len(rows) > 10
    assert (tmp_path / "experiments_summary.csv").is_file()
    assert (tmp_path / "experiments_summary.json").is_file()
    assert main(["--protocol", "legacy", "--output-dir", str(tmp_path)]) == 0


def test_section8_protocol_multi_seed_with_e1_to_e6_and_pox(tmp_path: Path) -> None:
    rows = run_section8_protocol(seeds=(100, 101, 102), output_dir=tmp_path)
    experiments = {r.experiment for r in rows}
    assert {
        "E1_STATIC",
        "E1_SHARED_MOBILE",
        "E2_PER_ATTACK",
        "E3_ABLATION",
        "E4_SCALABILITY",
        "E5_POX_CONTROLLER",
        "E6_SENSITIVITY",
    } <= experiments

    assert (tmp_path / "section8_10seed_results.csv").is_file()
    assert (tmp_path / "section8_10seed_results.json").is_file()

    # Check E4 memory, p99 latency, and probes_per_claim populated
    e4_rows = [r for r in rows if r.experiment == "E4_SCALABILITY"]
    assert all(r.peak_memory_kb > 0.0 and r.p99_latency_ms < 10.0 for r in e4_rows)
    assert all(r.probes_per_claim_mean >= 1.0 for r in e4_rows)

    # Check E5 POX repeat matches E2 under shared-mobile impairments
    e5_rows = [r for r in rows if r.experiment == "E5_POX_CONTROLLER"]
    assert len(e5_rows) == 4
    assert all(r.tpr_mean >= 0.75 for r in e5_rows)

    # Check E6 covers (k, N), weight profiles, and timeout sweeps
    e6_variants = {r.variant for r in rows if r.experiment == "E6_SENSITIVITY"}
    assert "w_kinematic_heavy" in e6_variants
    assert "dr=0.1_da=2.0" in e6_variants

    # Check ROC/PR sweep export
    roc_pts = run_roc_pr_sweep(seeds=(100, 101), output_dir=tmp_path)
    assert len(roc_pts) == 9
    assert (tmp_path / "section8_roc_pr_curve.csv").is_file()
    assert (tmp_path / "section8_roc_pr_curve.json").is_file()
