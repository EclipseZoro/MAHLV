"""Unit tests for POX OpenFlow 1.0 controller port (NFR8 portability)."""

from __future__ import annotations

import socket
import struct
from pathlib import Path

import pytest

from mahlv.core.config import LoggingConfig, MAHLVConfig, WindowsConfig
from mahlv.core.models import ClaimType, DecisionType
from mahlv.pox_app.mahlv_pox_app import MAHLVPoxCore, launch
from mahlv.ryu_app.packet_utils import ARP_OP_REPLY, ETHERTYPE_IPV4


class _MockPoxConn:
    def __init__(self) -> None:
        self.actions: list[tuple[str, dict]] = []

    def send_packet_out(self, port: int, data: bytes) -> None:
        self.actions.append(("packet_out", {"port": port, "len": len(data)}))

    def send_flow_stats_request(self, port: int, mac: str) -> None:
        self.actions.append(("flow_stats_req", {"port": port, "mac": mac}))

    def send_drop_flow_mod(self, in_port: int, mac: str, hard_timeout: int) -> None:
        self.actions.append(("drop_flow_mod", {"in_port": in_port, "mac": mac, "hard_timeout": hard_timeout}))


def _make_arp_reply(src_mac_hex: str, src_ip: str) -> bytes:
    eth = bytes.fromhex(f"ffffffffffff{src_mac_hex}0806")
    arp = (
        struct.pack("!HHBBH", 1, ETHERTYPE_IPV4, 6, 4, ARP_OP_REPLY)
        + bytes.fromhex(src_mac_hex)
        + socket.inet_aton(src_ip)
        + bytes.fromhex("0000000000fe")
        + socket.inet_aton("10.0.0.254")
    )
    return eth + arp


def test_pox_core_verifies_and_enforces_drop_on_reject(tmp_path: Path) -> None:
    cfg = MAHLVConfig(
        windows=WindowsConfig(T_p=0.01, delta_a=2.0, delta_f=2.0, delta_d=5.0, delta_r=0.5, n_min=5),
        logging=LoggingConfig(decision_log_path=str(tmp_path / "pox_decisions.jsonl")),
        rsu_coordinates={"rsu1": (0.0, 0.0), "rsu3": (500.0, 0.0)},
    )
    pox = MAHLVPoxCore(cfg, dpid_to_rsu={1: "rsu1", 3: "rsu3"})
    c1 = _MockPoxConn()
    c3 = _MockPoxConn()
    assert pox.on_connection_up(1, c1) == "rsu1"
    assert pox.on_connection_up(3, c3) == "rsu3"

    mac_hex = "aabbcc000010"
    mac_str = "aa:bb:cc:00:00:10"
    res1 = pox.on_packet_in(1, 1, _make_arp_reply(mac_hex, "10.0.0.10"), timestamp=100.0)
    assert res1 is not None and res1.claim_type == ClaimType.NEW_HOST
    pox.engine.record_association(mac_str, "rsu1", 100.0)

    res2 = pox.on_packet_in(3, 2, _make_arp_reply(mac_hex, "10.0.0.99"), timestamp=100.5)
    assert res2 is not None and res2.decision == DecisionType.REJECT
    assert any(kind == "packet_out" for kind, _ in c1.actions)
    assert any(kind == "drop_flow_mod" for kind, _ in c3.actions)


def test_pox_launch_requires_pox_runtime() -> None:
    with pytest.raises(RuntimeError, match="POX runtime"):
        launch()
