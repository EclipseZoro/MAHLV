"""Unit tests for verification signals r1..r5 (FR2-FR6)."""

from __future__ import annotations

import pytest

from mahlv.core.models import HostEvent, HostProfile
from mahlv.core.signals import (
    StubARPProbeProvider,
    StubFlowStatsProvider,
    compute_r1_association_consistency,
    compute_r3_kinematic_plausibility,
    compute_r5_binding_consistency,
)
from mahlv.core.tables import AssociationTable, DHCPBindingTable


def _make_profile(
    rsu_id: str = "rsu1",
    port: int = 1,
    ip: str = "10.0.0.1",
    last_seen: float = 100.0,
    intermediate: bool = False,
) -> HostProfile:
    return HostProfile(
        mac="aa:bb:cc:00:00:01",
        ip=ip,
        rsu_id=rsu_id,
        port=port,
        first_seen=90.0,
        last_seen=last_seen,
        intermediate_sighting=intermediate,
    )


def test_r1_association_consistency() -> None:
    assoc = AssociationTable()
    prof = _make_profile(rsu_id="rsu1")
    claim = HostEvent("aa:bb:cc:00:00:01", "10.0.0.1", "rsu2", 1, 105.0)

    # Missing entry -> 0.5
    assert compute_r1_association_consistency(prof, claim, assoc, delta_a=2.0) == 0.5

    # Still associated at old RSU -> 1.0
    assoc.record_assoc("aa:bb:cc:00:00:01", "rsu1", 90.0)
    assert compute_r1_association_consistency(prof, claim, assoc, delta_a=2.0) == 1.0

    # Disassociated within delta_a (exact boundary 2.0s) -> 0.0
    assoc.record_disassoc("aa:bb:cc:00:00:01", "rsu1", 103.0)
    assert compute_r1_association_consistency(prof, claim, assoc, delta_a=2.0) == 0.0

    # Stale disassociation (> delta_a) -> 0.5
    assoc.record_disassoc("aa:bb:cc:00:00:01", "rsu1", 102.9)
    assert compute_r1_association_consistency(prof, claim, assoc, delta_a=2.0) == 0.5

    # Disassoc timestamp after claim timestamp -> 0.5
    assoc.record_disassoc("aa:bb:cc:00:00:01", "rsu1", 106.0)
    assert compute_r1_association_consistency(prof, claim, assoc, delta_a=2.0) == 0.5


def test_r2_stub_arp_probe() -> None:
    arp = StubARPProbeProvider()
    assert arp.probe("aa:bb:cc:00:00:01", "10.0.0.1", "rsu1", 1, 0.05) == 0.0
    arp.set_reply("AA:BB:CC:00:00:01", True)
    assert arp.probe("aa:bb:cc:00:00:01", "10.0.0.1", "rsu1", 1, 0.05) == 1.0


def test_r3_kinematic_plausibility() -> None:
    coords = {
        "rsu1": (0.0, 0.0),
        "rsu2": (250.0, 0.0),   # d = 250 <= 2*150 (overlapping)
        "rsu3": (500.0, 0.0),   # d = 500 > 2*150 (coverage gap)
    }
    v_max = 30.0
    R_c = 150.0
    rho = 0.8

    # Same RSU (d_ij == 0) -> 0.0
    prof_same = _make_profile(rsu_id="rsu1", last_seen=100.0)
    claim_same = HostEvent("aa:bb:cc:00:00:01", "10.0.0.1", "rsu1", 2, 100.0)
    assert compute_r3_kinematic_plausibility(prof_same, claim_same, coords, v_max, R_c, rho) == 0.0

    # Plausible handoff to adjacent RSU: d=250m in dt=10s -> v=25 m/s <= 30 -> r3=0.0
    prof = _make_profile(rsu_id="rsu1", last_seen=100.0)
    claim_ok = HostEvent("aa:bb:cc:00:00:01", "10.0.0.1", "rsu2", 1, 110.0)
    assert compute_r3_kinematic_plausibility(prof, claim_ok, coords, v_max, R_c, rho) == 0.0

    # Fast handoff to adjacent RSU: d=250m in dt=5s -> v=50 m/s -> (50-30)/30 = 2/3
    claim_fast = HostEvent("aa:bb:cc:00:00:01", "10.0.0.1", "rsu2", 1, 105.0)
    r3_fast = compute_r3_kinematic_plausibility(prof, claim_fast, coords, v_max, R_c, rho)
    assert r3_fast == pytest.approx(2.0 / 3.0)

    # Teleportation / clipped to 1.0: d=250m in dt=1s -> v=250 -> clipped to 1.0
    claim_tp = HostEvent("aa:bb:cc:00:00:01", "10.0.0.1", "rsu2", 1, 101.0)
    assert compute_r3_kinematic_plausibility(prof, claim_tp, coords, v_max, R_c, rho) == 1.0

    # Coverage gap without intermediate sighting: d=500m in dt=25s -> v=20 <= 30, but g=1 -> max(0.0, 0.8) = 0.8
    claim_gap = HostEvent("aa:bb:cc:00:00:01", "10.0.0.1", "rsu3", 1, 125.0)
    assert compute_r3_kinematic_plausibility(prof, claim_gap, coords, v_max, R_c, rho) == 0.8

    # Coverage gap WITH intermediate sighting: g=0 -> 0.0
    prof_inter = _make_profile(rsu_id="rsu1", last_seen=100.0, intermediate=True)
    assert compute_r3_kinematic_plausibility(prof_inter, claim_gap, coords, v_max, R_c, rho) == 0.0

    # Unknown RSU raises ValueError
    claim_bad = HostEvent("aa:bb:cc:00:00:01", "10.0.0.1", "rsu99", 1, 110.0)
    with pytest.raises(ValueError, match="Unknown claimed RSU"):
        compute_r3_kinematic_plausibility(prof, claim_bad, coords, v_max, R_c, rho)


def test_r4_stub_flow_stats() -> None:
    flow = StubFlowStatsProvider()
    assert flow.check_continuity("aa:bb:cc:00:00:01", "rsu1", 1, n_min=5, delta_f=2.0) == 0.0
    flow.set_packet_delta("aa:bb:cc:00:00:01", 4)
    assert flow.check_continuity("aa:bb:cc:00:00:01", "rsu1", 1, n_min=5, delta_f=2.0) == 0.0
    flow.set_packet_delta("AA:BB:CC:00:00:01", 5)
    assert flow.check_continuity("aa:bb:cc:00:00:01", "rsu1", 1, n_min=5, delta_f=2.0) == 1.0


def test_r5_binding_consistency() -> None:
    dhcp = DHCPBindingTable()
    prof = _make_profile(ip="10.0.0.1")

    # Same IP -> 0.0
    claim_same_ip = HostEvent("aa:bb:cc:00:00:01", "10.0.0.1", "rsu2", 1, 110.0)
    assert compute_r5_binding_consistency(prof, claim_same_ip, dhcp, delta_d=5.0) == 0.0

    # Different IP without DHCP -> 1.0
    claim_new_ip = HostEvent("aa:bb:cc:00:00:01", "10.0.0.99", "rsu2", 1, 110.0)
    assert compute_r5_binding_consistency(prof, claim_new_ip, dhcp, delta_d=5.0) == 1.0

    # Different IP with valid DHCP within delta_d -> 0.0
    dhcp.record_binding("aa:bb:cc:00:00:01", "10.0.0.99", 107.0)
    assert compute_r5_binding_consistency(prof, claim_new_ip, dhcp, delta_d=5.0) == 0.0
