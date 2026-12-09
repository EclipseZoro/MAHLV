"""Unit tests for A1-A4 adversarial and benign mobility scenario simulator."""

from __future__ import annotations

from mahlv.core.engine import MAHLVEngine
from mahlv.core.signals import StubARPProbeProvider, StubFlowStatsProvider
from mahlv.testbed.scenarios import (
    evaluate_trace_on_engine,
    generate_scenario_trace,
)
from mahlv.testbed.topology import (
    generate_highway_topology,
    topology_to_mahlv_config,
)


def test_mahlv_detects_all_a1_to_a4_with_zero_false_positives() -> None:
    spec = generate_highway_topology(num_rsus=4, num_stations=50)
    cfg = topology_to_mahlv_config(spec)
    arp = StubARPProbeProvider()
    flow = StubFlowStatsProvider()
    engine = MAHLVEngine(cfg, arp_provider=arp, flow_provider=flow)

    trace = generate_scenario_trace(spec, num_benign=25, attacks_per_type=5, seed=7)
    metrics = evaluate_trace_on_engine(engine, arp, flow, trace)

    assert metrics.total_claims == 45
    assert metrics.tp == 20
    assert metrics.tn == 25
    assert metrics.fp == 0
    assert metrics.fn == 0
    assert metrics.detection_rate == 1.0
    assert metrics.false_positive_rate == 0.0
    assert metrics.mean_latency_ms < 10.0
