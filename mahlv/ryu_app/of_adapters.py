"""OpenFlow 1.3 adapters for MAHLV signals r2 (ARP probe) and r4 (flow stats)."""

from __future__ import annotations

import threading
from collections import deque
from typing import Any, Callable

from mahlv.core.models import normalize_mac


class DatapathRegistry:
    """Maps between MAHLV RSU IDs (e.g. 'rsu1') and OpenFlow datapath objects/dpids."""

    def __init__(self, dpid_to_rsu: dict[int, str] | None = None) -> None:
        self._dpid_to_rsu: dict[int, str] = dict(dpid_to_rsu or {})
        self._rsu_to_dpid: dict[str, int] = {v: k for k, v in self._dpid_to_rsu.items()}
        self._datapaths: dict[int, Any] = {}

    def register(self, dpid: int, datapath: Any, rsu_id: str | None = None) -> str:
        """Register an OpenFlow datapath and return its assigned rsu_id."""
        resolved_rsu = rsu_id or self._dpid_to_rsu.get(dpid) or f"rsu{dpid}"
        self._dpid_to_rsu[dpid] = resolved_rsu
        self._rsu_to_dpid[resolved_rsu] = dpid
        self._datapaths[dpid] = datapath
        return resolved_rsu

    def unregister(self, dpid: int) -> None:
        """Remove a disconnected datapath."""
        self._datapaths.pop(dpid, None)

    def get_rsu_id(self, dpid: int) -> str:
        """Return rsu_id for dpid (defaults to 'rsu<dpid>')."""
        return self._dpid_to_rsu.get(dpid, f"rsu{dpid}")

    def get_datapath(self, rsu_id: str) -> Any | None:
        """Return the OpenFlow datapath for rsu_id, or None if not connected."""
        dpid = self._rsu_to_dpid.get(rsu_id)
        if dpid is None:
            return None
        return self._datapaths.get(dpid)


class RyuARPProbeProvider:
    """Implements ARPProbeProvider (r2) via async OFPT_PACKET_OUT unicast ARP probes (FR3)."""

    def __init__(
        self,
        send_probe_fn: Callable[[str, int, str, str], None] | None = None,
    ) -> None:
        self._send_probe_fn = send_probe_fn
        self._lock = threading.Lock()
        self._pending: dict[tuple[str, str, int], threading.Event] = {}

    def set_send_probe_fn(self, fn: Callable[[str, int, str, str], None]) -> None:
        """Attach the OpenFlow OFPT_PACKET_OUT sender callback."""
        self._send_probe_fn = fn

    def record_arp_reply(self, mac: str, rsu_id: str, port: int) -> bool:
        """Signal that an ARP reply from mac arrived at (rsu_id, port).

        Returns True if a pending probe was matched, False otherwise.
        """
        key = (normalize_mac(mac), rsu_id, port)
        with self._lock:
            evt = self._pending.get(key)
            if evt is not None:
                evt.set()
                return True
        return False

    def probe(
        self,
        mac: str,
        ip: str,
        old_rsu: str,
        old_port: int,
        timeout: float,
    ) -> float:
        """Send unicast ARP probe at (old_rsu, old_port) and wait up to timeout (T_p)."""
        norm_mac = normalize_mac(mac)
        key = (norm_mac, old_rsu, old_port)
        evt = threading.Event()

        with self._lock:
            self._pending[key] = evt

        try:
            if self._send_probe_fn is not None:
                self._send_probe_fn(old_rsu, old_port, norm_mac, ip)
            replied = evt.wait(timeout=max(timeout, 0.0))
            return 1.0 if replied else 0.0
        finally:
            with self._lock:
                if self._pending.get(key) is evt:
                    self._pending.pop(key, None)


class RyuFlowStatsProvider:
    """Implements FlowStatsProvider (r4) using OpenFlow flow/port packet counters (FR5)."""

    def __init__(
        self,
        request_stats_fn: Callable[[str, int, str], None] | None = None,
        max_samples: int = 32,
    ) -> None:
        self._request_stats_fn = request_stats_fn
        self._max_samples = max_samples
        self._lock = threading.Lock()
        # Maps (mac, rsu_id, port) -> deque of (timestamp, packet_count)
        self._samples: dict[tuple[str, str, int], deque[tuple[float, int]]] = {}

    def set_request_stats_fn(self, fn: Callable[[str, int, str], None]) -> None:
        """Attach the OpenFlow OFPFlowStatsRequest sender callback."""
        self._request_stats_fn = fn

    def record_flow_stats(
        self,
        mac: str,
        rsu_id: str,
        port: int,
        packet_count: int,
        timestamp: float,
    ) -> None:
        """Record an observed packet_count sample for (mac, rsu_id, port) at timestamp."""
        key = (normalize_mac(mac), rsu_id, port)
        with self._lock:
            buf = self._samples.get(key)
            if buf is None:
                buf = deque(maxlen=self._max_samples)
                self._samples[key] = buf
            buf.append((timestamp, packet_count))

    def get_packet_delta(
        self,
        mac: str,
        old_rsu: str,
        old_port: int,
        delta_f: float,
    ) -> int:
        """Compute packet counter delta dn within the recent delta_f window."""
        key = (normalize_mac(mac), old_rsu, old_port)
        with self._lock:
            buf = self._samples.get(key)
            if not buf or len(buf) < 2:
                return 0
            latest_ts, latest_count = buf[-1]
            cutoff = latest_ts - delta_f
            baseline_count = latest_count
            for ts, count in buf:
                if ts >= cutoff:
                    baseline_count = count
                    break
            return max(0, latest_count - baseline_count)

    def check_continuity(
        self,
        mac: str,
        old_rsu: str,
        old_port: int,
        n_min: int,
        delta_f: float,
    ) -> float:
        """Return 1.0 if packet delta dn >= n_min within delta_f, else 0.0."""
        norm_mac = normalize_mac(mac)
        if self._request_stats_fn is not None:
            self._request_stats_fn(old_rsu, old_port, norm_mac)
        dn = self.get_packet_delta(norm_mac, old_rsu, old_port, delta_f)
        return 1.0 if dn >= n_min else 0.0
