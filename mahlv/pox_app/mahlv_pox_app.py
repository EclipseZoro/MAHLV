"""POX OpenFlow 1.0 controller adapter for MAHLV (proving NFR8 portability)."""

from __future__ import annotations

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


class MAHLVPoxCore:
    """POX OpenFlow 1.0 controller logic wrapping the shared MAHLVEngine."""

    def __init__(
        self,
        config: MAHLVConfig,
        dpid_to_rsu: dict[int, str] | None = None,
        reject_timeout_s: int = 30,
        reject_short_timeout_s: int = 5,
        decision_logger: DecisionLogger | None = None,
    ) -> None:
        self.config = config
        self.registry = DatapathRegistry(dpid_to_rsu)
        self.reject_timeout_s = reject_timeout_s
        self.reject_short_timeout_s = reject_short_timeout_s

        self.arp_provider = RyuARPProbeProvider(send_probe_fn=self.send_arp_probe)
        self.flow_provider = RyuFlowStatsProvider(request_stats_fn=self.request_flow_stats)
        self.logger = decision_logger if decision_logger is not None else DecisionLogger(config.logging.decision_log_path)
        self.engine = MAHLVEngine(
            config=config,
            arp_provider=self.arp_provider,
            flow_provider=self.flow_provider,
            decision_logger=self.logger,
        )

    def on_connection_up(self, dpid: int, connection: Any, rsu_id: str | None = None) -> str:
        """Register a POX OpenFlow 1.0 switch connection."""
        return self.registry.register(dpid, connection, rsu_id=rsu_id)

    def send_arp_probe(self, old_rsu: str, old_port: int, target_mac: str, target_ip: str) -> None:
        """Send unicast OpenFlow 1.0 ofp_packet_out ARP probe via POX connection."""
        conn = self.registry.get_datapath(old_rsu)
        if conn is None:
            return
        frame = build_unicast_arp_probe(
            src_mac=PROBE_SRC_MAC,
            src_ip=PROBE_SRC_IP,
            target_mac=target_mac,
            target_ip=target_ip,
        )
        conn.send_packet_out(port=old_port, data=frame)

    def request_flow_stats(self, old_rsu: str, old_port: int, mac: str) -> None:
        """Request OpenFlow 1.0 flow stats via POX connection."""
        conn = self.registry.get_datapath(old_rsu)
        if conn is None:
            return
        conn.send_flow_stats_request(port=old_port, mac=mac)

    def install_drop_rule(self, rsu_id: str, in_port: int, mac: str, hard_timeout: int) -> None:
        """Install temporary OpenFlow 1.0 drop rule (empty action list) via POX."""
        conn = self.registry.get_datapath(rsu_id)
        if conn is None:
            return
        conn.send_drop_flow_mod(in_port=in_port, mac=mac, hard_timeout=hard_timeout)

    def on_packet_in(
        self,
        dpid: int,
        in_port: int,
        data: bytes,
        timestamp: float | None = None,
    ) -> VerificationResult | None:
        """Handle POX PacketIn event through MAHLVEngine."""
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


def launch(config_path: str = str(DEFAULT_CONFIG_PATH)) -> MAHLVPoxCore:
    """POX module entrypoint (`pox.py mahlv.pox_app.mahlv_pox_app`)."""
    cfg = load_config(config_path)
    pox_core = MAHLVPoxCore(cfg)

    try:
        from pox.core import core  # type: ignore[import-not-found]
        import pox.openflow.libopenflow_01 as of  # type: ignore[import-not-found]
        from pox.lib.addresses import EthAddr  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("POX runtime (pox.core) is required to launch the live POX controller.") from exc

    class _PoxConnAdapter:
        def __init__(self, conn: Any) -> None:
            self._conn = conn

        def send_packet_out(self, port: int, data: bytes) -> None:
            msg = of.ofp_packet_out(data=data)
            msg.actions.append(of.ofp_action_output(port=port))
            self._conn.send(msg)

        def send_flow_stats_request(self, port: int, mac: str) -> None:
            req = of.ofp_stats_request(body=of.ofp_flow_stats_request())
            req.body.match.in_port = port
            req.body.match.dl_src = EthAddr(mac)
            self._conn.send(req)

        def send_drop_flow_mod(self, in_port: int, mac: str, hard_timeout: int) -> None:
            fm = of.ofp_flow_mod()
            fm.priority = 100
            fm.hard_timeout = hard_timeout
            fm.match.in_port = in_port
            fm.match.dl_src = EthAddr(mac)
            self._conn.send(fm)

    def _on_conn_up(event: Any) -> None:
        pox_core.on_connection_up(event.dpid, _PoxConnAdapter(event.connection))

    def _on_packet_in(event: Any) -> None:
        pox_core.on_packet_in(event.dpid, event.port, event.data)

    core.openflow.addListenerByName("ConnectionUp", _on_conn_up)
    core.openflow.addListenerByName("PacketIn", _on_packet_in)
    return pox_core
