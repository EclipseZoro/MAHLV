"""Unit tests for B1-B4 baseline detectors."""

from __future__ import annotations

from mahlv.eval.baselines import (
    GaoXuBaseline,
    RandomForestBaseline,
    SecureBinderBaseline,
    TopoGuardBaseline,
)
from mahlv.testbed.scenarios import ScenarioKind, generate_scenario_trace
from mahlv.testbed.topology import generate_highway_topology, topology_to_mahlv_config


def test_baselines_b1_to_b4_on_a1_to_a4_trace() -> None:
    spec = generate_highway_topology(num_rsus=4, num_stations=50)
    cfg = topology_to_mahlv_config(spec)
    train_trace = generate_scenario_trace(spec, num_benign=20, attacks_per_type=5, seed=1)
    test_trace = generate_scenario_trace(spec, num_benign=20, attacks_per_type=5, seed=2)

    b1 = TopoGuardBaseline().evaluate_trace(test_trace, cfg)
    b2 = SecureBinderBaseline().evaluate_trace(test_trace, cfg)
    b3 = GaoXuBaseline().evaluate_trace(test_trace, cfg)

    rf = RandomForestBaseline(n_trees=15, seed=42)
    rf.fit(train_trace, cfg)
    b4 = rf.evaluate_trace(test_trace, cfg)

    assert b1.total_claims == 40
    assert b2.total_claims == 40
    assert b3.total_claims == 40
    assert b4.total_claims == 40

    # B3 (kinematic-only) misses timing-aware/neighbour-RSU/suppression attacks (A2-A4)
    a2_a4_count = sum(
        1
        for s in test_trace
        if s.kind
        in (
            ScenarioKind.A2_TIMING_AWARE,
            ScenarioKind.A3_NEIGHBOUR_RSU,
            ScenarioKind.A4_VICTIM_SUPPRESSION,
        )
    )
    assert b3.fn >= a2_a4_count
    assert b4.detection_rate > b3.detection_rate
