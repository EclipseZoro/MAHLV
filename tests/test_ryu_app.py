"""Unit tests for MAHLVControllerCore OpenFlow 1.3 integration (mocked datapaths)."""

from __future__ import annotations

import socket
import struct
from pathlib import Path
from types import SimpleNamespace

from mahlv.core.config import LoggingConfig, MAHLVConfig, WindowsConfig
from mahlv.core.models import ClaimType, DecisionType
from mahlv.ryu_app.mahlv_ryu_app import MAHLVControllerCore
from mahlv.ryu_app.packet_utils import ARP_OP_REPLY, ETHERTYPE_ARP, ETHERTYPE_IPV4


class _MockParser:
    def OFPMatch(self, **kwargs):
        return {"type": "OFPMatch", **kwargs}

    def OFPActionOutput(self, port, max_len=None):
        return {"type": "OFPActionOutput", "port": port, "max_len": max_len}

    def OFPInstructionActions(self, inst_type, actions):
        return {"type": "OFPInstructionActions", "inst_type": inst_type, "actions": actions}

    def OFPFlowMod(self, **kwargs):
        return {"type": "OFPFlowMod", **kwargs}

    def OFPPacketOut(self, **kwargs):
        return {"type": "OFPPacketOut", **kwargs}

    def OFPFlowStatsRequest(self, **kwargs):
        return {"type": "OFPFlowStatsRequest", **kwargs}


class _MockDatapath:
    def __init__(self, dpid: int) -> None:
        self.id = dpid
        self.ofproto = SimpleNamespace(
            OFPP_CONTROLLER=0xFFFFFFFD,
            OFPCML_NO_BUFFER=0xFFFF,
            OFPIT_APPLY_ACTIONS=4,
            OFP_NO_BUFFER=0xFFFFFFFF,
        )
        self.ofproto_parser = _MockParser()
        self.sent_msgs: list[dict] = []

    def send_msg(self, msg: dict) -> None:
        self.sent_msgs.append(msg)


def _make_arp_frame(src_mac_hex: str, src_ip: str, opcode: int = ARP_OP_REPLY) -> bytes:
    eth = bytes.fromhex(f"ffffffffffff{src_mac_hex}0806")
    arp = (
        struct.pack("!HHBBH", 1, ETHERTYPE_ARP if False else ETHERTYPE_IPV4, 6, 4, opcode)
        + bytes.fromhex(src_mac_hex)
        + socket.inet_aton(src_ip)
        + bytes.fromhex("0000000000fe")
        + socket.inet_aton("10.0.0.254")
    )
    return eth + arp


def test_controller_core_switch_features_and_drop_on_reject(tmp_path: Path) -> None:
    cfg = MAHLVConfig(
        windows=WindowsConfig(T_p=0.01, delta_a=2.0, delta_f=2.0, delta_d=5.0, delta_r=0.5, n_min=5),
        logging=LoggingConfig(decision_log_path=str(tmp_path / "of_decisions.jsonl")),
        rsu_coordinates={"rsu1": (0.0, 0.0), "rsu3": (500.0, 0.0)},
    )
    ctrl = MAHLVControllerCore(cfg, dpid_to_rsu={1: "rsu1", 3: "rsu3"})
    dp1 = _MockDatapath(1)
    dp3 = _MockDatapath(3)

    assert ctrl.on_switch_features(1, dp1) == "rsu1"
    assert ctrl.on_switch_features(3, dp3) == "rsu3"
    # Table-miss rule installed on both switches
    assert dp1.sent_msgs[0]["type"] == "OFPFlowMod"
    assert dp1.sent_msgs[0]["priority"] == 0

    # 1. Host registers at rsu1
    mac_hex = "aabbcc000001"
    mac_str = "aa:bb:cc:00:00:01"
    res1 = ctrl.on_packet_in(1, 1, _make_arp_frame(mac_hex, "10.0.0.1"), timestamp=100.0)
    assert res1 is not None
    assert res1.claim_type == ClaimType.NEW_HOST
    ctrl.engine.record_association(mac_str, "rsu1", 100.0)

    # 2. Simulate active flow stats reply on rsu1 (delta = 10 >= n_min=5)
    ctrl.on_flow_stats_reply(
        1,
        [
            SimpleNamespace(match={"eth_src": mac_str, "in_port": 1}, packet_count=10),
            SimpleNamespace(match={"eth_src": mac_str, "in_port": 1}, packet_count=20),
        ],
        timestamp=100.4,
    )

    # 3. Spoofed migration claim at rsu3 (500m away in 0.5s) with different IP -> REJECT + OFPFlowMod drop
    res2 = ctrl.on_packet_in(3, 2, _make_arp_frame(mac_hex, "10.0.0.99"), timestamp=100.5)
    assert res2 is not None
    assert res2.claim_type == ClaimType.MIGRATION_CLAIM
    assert res2.decision == DecisionType.REJECT

    # Verify ARP probe was sent on dp1, flow stats requested on dp1, and drop rule installed on dp3
    dp1_types = [m["type"] for m in dp1.sent_msgs]
    assert "OFPPacketOut" in dp1_types
    assert "OFPFlowStatsRequest" in dp1_types

    drop_mods = [m for m in dp3.sent_msgs if m["type"] == "OFPFlowMod" and m.get("priority") == 100]
    assert len(drop_mods) == 1
    assert drop_mods[0]["instructions"] == []
    assert drop_mods[0]["hard_timeout"] == 30


def test_controller_core_recheck_reject_short_installs_drop_rule(tmp_path: Path) -> None:
    cfg = MAHLVConfig(
        windows=WindowsConfig(T_p=0.01, delta_a=2.0, delta_f=2.0, delta_d=5.0, delta_r=0.5, n_min=5),
        logging=LoggingConfig(decision_log_path=str(tmp_path / "recheck_drop.jsonl")),
        rsu_coordinates={"rsu1": (0.0, 0.0), "rsu2": (250.0, 0.0)},
    )
    ctrl = MAHLVControllerCore(cfg, dpid_to_rsu={1: "rsu1", 2: "rsu2"})
    dp1 = _MockDatapath(1)
    dp2 = _MockDatapath(2)
    ctrl.on_switch_features(1, dp1)
    ctrl.on_switch_features(2, dp2)

    mac_hex = "aabbcc000077"
    mac_str = "aa:bb:cc:00:00:77"
    ctrl.on_packet_in(1, 1, _make_arp_frame(mac_hex, "10.0.0.77"), timestamp=100.0)
    ctrl.engine.record_association(mac_str, "rsu1", 100.0)

    # Plausible speed (250m in 10s), still associated (r1=1.0 -> S=0.20 in [0.175, 0.35)) -> RECHECK
    res = ctrl.on_packet_in(2, 1, _make_arp_frame(mac_hex, "10.0.0.77"), timestamp=110.0)
    assert res is not None and res.decision == DecisionType.RECHECK

    # Recheck fires with no disassoc -> REJECT_SHORT + drop rule with hard_timeout=5 on dp2
    due_res = ctrl.poll_due_rechecks(110.5)
    assert len(due_res) == 1
    assert due_res[0].decision == DecisionType.REJECT_SHORT
    drop_mods = [m for m in dp2.sent_msgs if m["type"] == "OFPFlowMod" and m.get("priority") == 100]
    assert len(drop_mods) == 1
    assert drop_mods[0]["hard_timeout"] == 5
    assert drop_mods[0]["instructions"] == []
