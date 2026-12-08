"""Verification signals r1..r5 for MAHLV (FR2-FR6)."""

from __future__ import annotations

import math
from typing import Callable, Protocol

from mahlv.core.models import HostEvent, HostProfile, normalize_mac
from mahlv.core.tables import AssociationTable, DHCPBindingTable


def compute_r1_association_consistency(
    profile: HostProfile,
    claim: HostEvent,
    assoc_table: AssociationTable,
    delta_a: float,
) -> float:
    """Compute r1 in {0.0, 0.5, 1.0} from old RSU association state (FR2).

    - 0.0 if old RSU reported disassociated and 0 <= (t_c - t_disassoc) <= delta_a.
    - 1.0 if old RSU still lists the host as associated at t_c.
    - 0.5 otherwise (missing entry, different RSU, or stale/future disassoc).
    """
    entry = assoc_table.get(profile.mac)
    if entry is None or entry.rsu_id != profile.rsu_id:
        return 0.5

    t_c = claim.timestamp
    if entry.t_disassoc is None:
        return 1.0 if entry.t_assoc <= t_c else 0.5

    elapsed = t_c - entry.t_disassoc
    if 0.0 <= elapsed <= delta_a:
        return 0.0
    return 0.5


class ARPProbeProvider(Protocol):
    """Pluggable interface for Signal 2: Old-Location ARP Probe r2 (FR3)."""

    def probe(
        self,
        mac: str,
        ip: str,
        old_rsu: str,
        old_port: int,
        timeout: float,
    ) -> float:
        """Return 1.0 if original host replies at (old_rsu, old_port) within timeout, else 0.0."""
        ...


class StubARPProbeProvider:
    """Phase 1 stub for r2 (returns configured response or 0.0 by default)."""

    def __init__(
        self,
        responder: Callable[[str, str, str, int, float], bool] | None = None,
    ) -> None:
        self._responder = responder
        self._overrides: dict[str, float] = {}

    def set_reply(self, mac: str, replied: bool) -> None:
        """Configure a deterministic probe outcome for a specific MAC."""
        self._overrides[normalize_mac(mac)] = 1.0 if replied else 0.0

    def probe(
        self,
        mac: str,
        ip: str,
        old_rsu: str,
        old_port: int,
        timeout: float,
    ) -> float:
        key = normalize_mac(mac)
        if key in self._overrides:
            return self._overrides[key]
        if self._responder is not None:
            return 1.0 if self._responder(key, ip, old_rsu, old_port, timeout) else 0.0
        return 0.0


def compute_r3_kinematic_plausibility(
    profile: HostProfile,
    claim: HostEvent,
    rsu_coordinates: dict[str, tuple[float, float]],
    v_max: float,
    R_c: float,
    rho: float,
) -> float:
    """Compute r3 in [0.0, 1.0] from kinematic speed and coverage gap (FR4)."""
    if profile.rsu_id not in rsu_coordinates:
        raise ValueError(f"Unknown old RSU ID in rsu_coordinates: {profile.rsu_id}")
    if claim.rsu_id not in rsu_coordinates:
        raise ValueError(f"Unknown claimed RSU ID in rsu_coordinates: {claim.rsu_id}")

    x1, y1 = rsu_coordinates[profile.rsu_id]
    x2, y2 = rsu_coordinates[claim.rsu_id]
    d_ij = math.hypot(x2 - x1, y2 - y1)

    if d_ij == 0.0:
        return 0.0

    dt = max(claim.timestamp - profile.last_seen, 1e-6)
    v = d_ij / dt
    r3_kin = min(max((v - v_max) / v_max, 0.0), 1.0)

    g = 1 if (d_ij > 2.0 * R_c and not profile.intermediate_sighting) else 0
    return max(r3_kin, rho * g)


class FlowStatsProvider(Protocol):
    """Pluggable interface for Signal 4: Flow Continuity r4 (FR5)."""

    def check_continuity(
        self,
        mac: str,
        old_rsu: str,
        old_port: int,
        n_min: int,
        delta_f: float,
    ) -> float:
        """Return 1.0 if packet counter delta dn >= n_min at old port within delta_f, else 0.0."""
        ...


class StubFlowStatsProvider:
    """Phase 1 stub for r4 (returns 1.0 when configured delta dn >= n_min, else 0.0)."""

    def __init__(self) -> None:
        self._packet_deltas: dict[str, int] = {}

    def set_packet_delta(self, mac: str, dn: int) -> None:
        """Configure simulated packet counter delta dn for a MAC."""
        self._packet_deltas[normalize_mac(mac)] = dn

    def check_continuity(
        self,
        mac: str,
        old_rsu: str,
        old_port: int,
        n_min: int,
        delta_f: float,
    ) -> float:
        dn = self._packet_deltas.get(normalize_mac(mac), 0)
        return 1.0 if dn >= n_min else 0.0


def compute_r5_binding_consistency(
    profile: HostProfile,
    claim: HostEvent,
    dhcp_table: DHCPBindingTable,
    delta_d: float,
) -> float:
    """Compute r5 in {0.0, 1.0} from IP-MAC binding consistency (FR6).

    Returns 1.0 if claimed_ip != profile.ip AND no valid DHCP binding for
    (mac, claimed_ip) occurred within delta_d before t_c; else 0.0.
    """
    if claim.ip == profile.ip:
        return 0.0
    if dhcp_table.has_valid_binding(claim.mac, claim.ip, claim.timestamp, delta_d):
        return 0.0
    return 1.0
