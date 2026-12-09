"""Unit tests for OpenFlow 1.3 signal adapters (RyuARPProbeProvider & RyuFlowStatsProvider)."""

from __future__ import annotations

import threading
import time

from mahlv.ryu_app.of_adapters import (
    DatapathRegistry,
    RyuARPProbeProvider,
    RyuFlowStatsProvider,
)


def test_datapath_registry() -> None:
    reg = DatapathRegistry({1: "rsu1", 2: "rsu2"})
    dp1 = object()
    assert reg.register(1, dp1) == "rsu1"
    assert reg.get_rsu_id(1) == "rsu1"
    assert reg.get_datapath("rsu1") is dp1
    assert reg.get_datapath("rsu2") is None

    # Default naming for unmapped dpid
    dp3 = object()
    assert reg.register(3, dp3) == "rsu3"
    assert reg.get_datapath("rsu3") is dp3

    reg.unregister(1)
    assert reg.get_datapath("rsu1") is None


def test_ryu_arp_probe_provider_timeout_and_reply() -> None:
    sent_probes: list[tuple[str, int, str, str]] = []
    arp = RyuARPProbeProvider(send_probe_fn=lambda rsu, port, mac, ip: sent_probes.append((rsu, port, mac, ip)))

    # No reply -> returns 0.0 after timeout
    assert arp.probe("AA:BB:CC:00:00:01", "10.0.0.1", "rsu1", 1, timeout=0.01) == 0.0
    assert sent_probes == [("rsu1", 1, "aa:bb:cc:00:00:01", "10.0.0.1")]

    # Reply arrives from another thread -> returns 1.0
    def reply_soon() -> None:
        time.sleep(0.01)
        matched = arp.record_arp_reply("aa:bb:cc:00:00:01", "rsu1", 1)
        assert matched is True

    t = threading.Thread(target=reply_soon)
    t.start()
    score = arp.probe("aa:bb:cc:00:00:01", "10.0.0.1", "rsu1", 1, timeout=0.5)
    t.join()
    assert score == 1.0

    # Reply on wrong port does not match
    assert arp.record_arp_reply("aa:bb:cc:00:00:01", "rsu1", 2) is False


def test_ryu_flow_stats_provider() -> None:
    requests: list[tuple[str, int, str]] = []
    flow = RyuFlowStatsProvider(request_stats_fn=lambda rsu, port, mac: requests.append((rsu, port, mac)))

    mac = "aa:bb:cc:00:00:02"
    # Insufficient samples -> 0.0
    assert flow.check_continuity(mac, "rsu1", 1, n_min=5, delta_f=2.0) == 0.0
    assert requests == [("rsu1", 1, mac)]

    # Samples within delta_f = 2.0s: delta = 18 - 10 = 8 >= 5 -> 1.0
    flow.record_flow_stats(mac, "rsu1", 1, packet_count=10, timestamp=100.0)
    flow.record_flow_stats(mac, "rsu1", 1, packet_count=18, timestamp=101.5)
    assert flow.check_continuity(mac, "rsu1", 1, n_min=5, delta_f=2.0) == 1.0

    # Stale old sample outside delta_f=2.0s: only [104.0..105.0] counts -> delta = 20 - 18 = 2 < 5 -> 0.0
    flow.record_flow_stats(mac, "rsu1", 1, packet_count=18, timestamp=104.0)
    flow.record_flow_stats(mac, "rsu1", 1, packet_count=20, timestamp=105.0)
    assert flow.check_continuity(mac, "rsu1", 1, n_min=5, delta_f=2.0) == 0.0
