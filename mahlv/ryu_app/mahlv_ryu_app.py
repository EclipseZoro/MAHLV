"""Ryu OpenFlow 1.3 controller application for MAHLV (Phase 2)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from mahlv.core.config import MAHLVConfig, load_config
from mahlv.core.engine import MAHLVEngine
from mahlv.core.logger import DecisionLogger
from mahlv.core.models import DecisionType, HostEvent, VerificationResult
from mahlv.ryu_app.of_adapters import (
    DatapathRegistry,
    RyuARPProbeProvider,
    RyuFlowStatsProvider,
)
from mahlv.ryu_app.packet_utils import (
    ARP_OP_REPLY,
    build_unicast_arp_probe,
    parse_packet,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "mahlv_default.yaml"
PROBE_SRC_MAC = "00:00:00:00:00:fe"
PROBE_SRC_IP = "10.0.0.254"


class MAHLVControllerCore:
    """OpenFlow 1.3 controller logic bridging Ryu datapaths and MAHLVEngine."""

    def __init__(
        self,
        config: MAHLVConfig,
        dpid_to_rsu: dict[int, str] | None = None,
        reject_timeout_s: int = 30,
        reject_short_timeout_s: int = 5,
    ) -> None:
        self.config = config
        self.registry = DatapathRegistry(dpid_to_rsu)
        self.reject_timeout_s = reject_timeout_s
        self.reject_short_timeout_s = reject_short_timeout_s

        self.arp_provider = RyuARPProbeProvider(send_probe_fn=self.send_arp_probe)
        self.flow_provider = RyuFlowStatsProvider(request_stats_fn=self.request_flow_stats)
        self.logger = DecisionLogger(config.logging.decision_log_path)
        self.engine = MAHLVEngine(
            config=config,
            arp_provider=self.arp_provider,
            flow_provider=self.flow_provider,
            decision_logger=self.logger,
        )

    def on_switch_features(self, dpid: int, datapath: Any, rsu_id: str | None = None) -> str:
        """Register switch datapath and install table-miss send-to-controller rule."""
        assigned_rsu = self.registry.register(dpid, datapath, rsu_id=rsu_id)
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)]
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        mod = parser.OFPFlowMod(datapath=datapath, priority=0, match=match, instructions=inst)
        datapath.send_msg(mod)
        return assigned_rsu

    def send_arp_probe(self, old_rsu: str, old_port: int, target_mac: str, target_ip: str) -> None:
        """Send unicast OFPT_PACKET_OUT ARP probe to (old_rsu, old_port) (FR3)."""
        datapath = self.registry.get_datapath(old_rsu)
        if datapath is None:
            return
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        frame = build_unicast_arp_probe(
            src_mac=PROBE_SRC_MAC,
            src_ip=PROBE_SRC_IP,
            target_mac=target_mac,
            target_ip=target_ip,
        )
        actions = [parser.OFPActionOutput(old_port)]
        out = parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=ofproto.OFP_NO_BUFFER,
            in_port=ofproto.OFPP_CONTROLLER,
            actions=actions,
            data=frame,
        )
        datapath.send_msg(out)

    def request_flow_stats(self, old_rsu: str, old_port: int, mac: str) -> None:
        """Send OFPFlowStatsRequest for (mac, old_port) on old_rsu (FR5)."""
        datapath = self.registry.get_datapath(old_rsu)
        if datapath is None:
            return
        parser = datapath.ofproto_parser
        match = parser.OFPMatch(in_port=old_port, eth_src=mac)
        req = parser.OFPFlowStatsRequest(datapath=datapath, match=match)
        datapath.send_msg(req)

    def install_drop_rule(
        self,
        rsu_id: str,
        in_port: int,
        mac: str,
        hard_timeout: int,
    ) -> None:
        """Install temporary OFPT_FLOW_MOD drop rule for rejected spoofed claims (FR8)."""
        datapath = self.registry.get_datapath(rsu_id)
        if datapath is None:
            return
        parser = datapath.ofproto_parser
        match = parser.OFPMatch(in_port=in_port, eth_src=mac)
        # Empty instructions list => OpenFlow 1.3 drop action
        mod = parser.OFPFlowMod(
            datapath=datapath,
            priority=100,
            hard_timeout=hard_timeout,
            match=match,
            instructions=[],
        )
        datapath.send_msg(mod)

    def on_flow_stats_reply(self, dpid: int, stats: list[Any], timestamp: float | None = None) -> None:
        """Ingest OFPFlowStatsReply entries into RyuFlowStatsProvider."""
        now = time.time() if timestamp is None else timestamp
        rsu_id = self.registry.get_rsu_id(dpid)
        for stat in stats:
            match = getattr(stat, "match", {})
            mac = match.get("eth_src") if hasattr(match, "get") else None
            in_port = match.get("in_port") if hasattr(match, "get") else None
            if mac is not None and in_port is not None:
                self.flow_provider.record_flow_stats(
                    mac=mac,
                    rsu_id=rsu_id,
                    port=int(in_port),
                    packet_count=int(stat.packet_count),
                    timestamp=now,
                )

    def on_packet_in(
        self,
        dpid: int,
        in_port: int,
        data: bytes,
        timestamp: float | None = None,
    ) -> VerificationResult | None:
        """Handle OFPT_PACKET_IN: DHCP snooping, ARP probe reply matching, and MAHLV check."""
        parsed = parse_packet(data)
        if parsed is None:
            return None

        now = time.time() if timestamp is None else timestamp
        rsu_id = self.registry.get_rsu_id(dpid)

        if parsed.dhcp_ack_mac and parsed.dhcp_ack_ip:
            self.engine.record_dhcp_binding(parsed.dhcp_ack_mac, parsed.dhcp_ack_ip, now)

        if parsed.arp_opcode == ARP_OP_REPLY:
            self.arp_provider.record_arp_reply(parsed.src_mac, rsu_id, in_port)

        event = HostEvent(
            mac=parsed.src_mac,
            ip=parsed.src_ip or "0.0.0.0",
            rsu_id=rsu_id,
            port=in_port,
            timestamp=now,
        )
        result = self.engine.process_event(event)

        if result.decision == DecisionType.REJECT:
            self.install_drop_rule(rsu_id, in_port, parsed.src_mac, self.reject_timeout_s)
        elif result.decision == DecisionType.REJECT_SHORT:
            self.install_drop_rule(rsu_id, in_port, parsed.src_mac, self.reject_short_timeout_s)

        return result

    def poll_due_rechecks(self, now: float | None = None) -> list[VerificationResult]:
        """Process due RECHECK claims and enforce REJECT_SHORT drop rules."""
        ts = time.time() if now is None else now
        due = self.engine.pending_rechecks.due_entries(ts)
        results: list[VerificationResult] = []
        for entry in due:
            res = self.engine.process_recheck(entry.claim.mac, eval_timestamp=ts)
            if res is not None:
                results.append(res)
                if res.decision == DecisionType.REJECT_SHORT:
                    self.install_drop_rule(
                        entry.claim.rsu_id,
                        entry.claim.port,
                        entry.claim.mac,
                        self.reject_short_timeout_s,
                    )
        return results


try:
    from ryu.base import app_manager
    from ryu.controller import ofp_event
    from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
    from ryu.lib import hub
    from ryu.ofproto import ofproto_v1_3

    class MAHLVRyuApp(app_manager.RyuApp):
        """Ryu OpenFlow 1.3 App entrypoint for MAHLV."""

        OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            cfg_path = os.environ.get("MAHLV_CONFIG", str(DEFAULT_CONFIG_PATH))
            cfg = load_config(cfg_path)
            self.core = MAHLVControllerCore(cfg)
            self._recheck_thread = hub.spawn(self._recheck_loop)

        def _recheck_loop(self) -> None:
            interval = min(0.1, self.core.config.windows.delta_r / 2.0)
            while True:
                self.core.poll_due_rechecks()
                hub.sleep(interval)

        @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
        def switch_features_handler(self, ev: Any) -> None:
            dp = ev.msg.datapath
            self.core.on_switch_features(dp.id, dp)

        @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
        def packet_in_handler(self, ev: Any) -> None:
            msg = ev.msg
            dp = msg.datapath
            in_port = msg.match["in_port"]
            now = time.time()
            # Fast-path ARP reply wakeup before spawning so waiting probes never deadlock the hub
            parsed = parse_packet(msg.data)
            if parsed is not None and parsed.arp_opcode == ARP_OP_REPLY:
                rsu_id = self.core.registry.get_rsu_id(dp.id)
                self.core.arp_provider.record_arp_reply(parsed.src_mac, rsu_id, in_port)
            hub.spawn(self.core.on_packet_in, dp.id, in_port, msg.data, now)

        @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
        def flow_stats_reply_handler(self, ev: Any) -> None:
            self.core.on_flow_stats_reply(ev.msg.datapath.id, ev.msg.body)

except ImportError:
    MAHLVRyuApp = None  # type: ignore[assignment,misc]
