"""Integration and unit tests for MAHLVEngine decision pipeline (FR8, FR10, NFR1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mahlv.core.config import MAHLVConfig
from mahlv.core.engine import MAHLVEngine
from mahlv.core.logger import DecisionLogger
from mahlv.core.models import ClaimType, DecisionType, HostEvent
from mahlv.core.signals import StubARPProbeProvider, StubFlowStatsProvider


def _make_engine(tmp_path: Path | None = None) -> tuple[MAHLVEngine, StubARPProbeProvider, StubFlowStatsProvider]:
    cfg = MAHLVConfig(
        rsu_coordinates={
            "rsu1": (0.0, 0.0),
            "rsu2": (250.0, 0.0),
            "rsu3": (500.0, 0.0),
        }
    )
    arp = StubARPProbeProvider()
    flow = StubFlowStatsProvider()
    logger = DecisionLogger(tmp_path / "decisions.jsonl") if tmp_path else DecisionLogger(None)
    engine = MAHLVEngine(cfg, arp_provider=arp, flow_provider=flow, decision_logger=logger)
    return engine, arp, flow


def test_engine_legitimate_handoff_accepts(tmp_path: Path) -> None:
    engine, _, _ = _make_engine(tmp_path)
    mac = "aa:bb:cc:00:00:01"

    # Initial registration + association
    res1 = engine.process_event(HostEvent(mac, "10.0.0.1", "rsu1", 1, 100.0))
    assert res1.claim_type == ClaimType.NEW_HOST
    assert res1.decision is None
    engine.record_association(mac, "rsu1", 100.0)

    # Refresh at rsu1
    res2 = engine.process_event(HostEvent(mac, "10.0.0.1", "rsu1", 1, 105.0))
    assert res2.claim_type == ClaimType.REFRESH
    assert res2.decision is None

    # Legitimate disassoc + plausible handoff to rsu2 (250m in 10s = 25 m/s <= 30)
    engine.record_disassociation(mac, "rsu1", 114.0)
    res3 = engine.process_event(HostEvent(mac, "10.0.0.1", "rsu2", 2, 115.0))
    assert res3.claim_type == ClaimType.MIGRATION_CLAIM
    assert res3.decision == DecisionType.ACCEPT
    assert res3.score == pytest.approx(0.0)
    assert res3.latency_ms < 10.0

    # Profile updated & score recorded in threshold manager
    prof = engine.profile_store.get(mac)
    assert prof.rsu_id == "rsu2"
    assert prof.port == 2
    assert engine.threshold_manager.count == 1


def test_engine_hijack_attack_rejects() -> None:
    engine, arp, flow = _make_engine()
    mac = "aa:bb:cc:00:00:02"

    engine.process_event(HostEvent(mac, "10.0.0.2", "rsu1", 1, 100.0))
    engine.record_association(mac, "rsu1", 100.0)

    # Attacker claims host at rsu3 (500m away) 0.5s later while victim is still active at rsu1
    arp.set_reply(mac, True)
    flow.set_packet_delta(mac, 10)
    res = engine.process_event(HostEvent(mac, "10.0.0.2", "rsu3", 3, 100.5))

    assert res.decision == DecisionType.REJECT
    assert res.score >= res.tau_high
    # Profile must remain at rsu1
    assert engine.profile_store.get(mac).rsu_id == "rsu1"


def test_engine_recheck_flow_accept_and_reject_short() -> None:
    engine, _, _ = _make_engine()
    mac_ok = "aa:bb:cc:00:00:03"
    mac_bad = "aa:bb:cc:00:00:04"

    # Case A: RECHECK -> resolves to ACCEPT on second evaluation
    engine.process_event(HostEvent(mac_ok, "10.0.0.3", "rsu1", 1, 100.0))
    engine.record_association(mac_ok, "rsu1", 100.0)
    # Missing disassoc (r1=1.0 -> 0.2), plausible speed (r3=0.0) => S=0.2 in [0.2, 0.4) -> RECHECK
    res_init = engine.process_event(HostEvent(mac_ok, "10.0.0.3", "rsu2", 1, 110.0))
    assert res_init.decision == DecisionType.RECHECK
    assert mac_ok in engine.pending_rechecks

    # Disassoc arrives before recheck due_at (110.5)
    engine.record_disassociation(mac_ok, "rsu1", 110.2)
    due_results = engine.process_due_rechecks(110.5)
    assert len(due_results) == 1
    assert due_results[0].decision == DecisionType.ACCEPT
    assert engine.profile_store.get(mac_ok).rsu_id == "rsu2"

    # Case B: RECHECK -> still suspicious -> REJECT_SHORT
    engine.process_event(HostEvent(mac_bad, "10.0.0.4", "rsu1", 1, 200.0))
    engine.record_association(mac_bad, "rsu1", 200.0)
    res_bad = engine.process_event(HostEvent(mac_bad, "10.0.0.4", "rsu2", 1, 210.0))
    assert res_bad.decision == DecisionType.RECHECK

    # No disassoc arrives -> still r1=1.0 -> S'=0.2 >= tau_low -> REJECT_SHORT
    res_second = engine.process_recheck(mac_bad, 210.5)
    assert res_second is not None
    assert res_second.decision == DecisionType.REJECT_SHORT
    assert engine.profile_store.get(mac_bad).rsu_id == "rsu1"
