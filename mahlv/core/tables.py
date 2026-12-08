"""O(1) hash-table data structures for MAHLV state management (NFR1, NFR2)."""

from __future__ import annotations

from mahlv.core.models import (
    AssociationEntry,
    DHCPBindingEntry,
    HostEvent,
    HostProfile,
    PendingRecheckEntry,
    normalize_mac,
)


class HostProfileStore:
    """O(1) hash-table mapping MAC address -> HostProfile."""

    def __init__(self) -> None:
        self._profiles: dict[str, HostProfile] = {}

    def __len__(self) -> int:
        return len(self._profiles)

    def __contains__(self, mac: str) -> bool:
        return normalize_mac(mac) in self._profiles

    def get(self, mac: str) -> HostProfile | None:
        """Return the HostProfile for mac, or None if not registered."""
        return self._profiles.get(normalize_mac(mac))

    def register(self, event: HostEvent) -> HostProfile:
        """Register a new host profile from an initial HostEvent."""
        mac = normalize_mac(event.mac)
        profile = HostProfile(
            mac=mac,
            ip=event.ip,
            rsu_id=event.rsu_id,
            port=event.port,
            first_seen=event.timestamp,
            last_seen=event.timestamp,
            intermediate_sighting=False,
            location_history=[(event.rsu_id, event.port, event.timestamp)],
        )
        self._profiles[mac] = profile
        return profile

    def update_refresh(self, mac: str, timestamp: float) -> HostProfile:
        """Update last_seen timestamp on a same-location REFRESH event."""
        profile = self._profiles[normalize_mac(mac)]
        if timestamp > profile.last_seen:
            profile.last_seen = timestamp
        return profile

    def update_location(
        self,
        mac: str,
        rsu_id: str,
        port: int,
        ip: str,
        timestamp: float,
    ) -> HostProfile:
        """Commit a verified migration to the host's profile."""
        profile = self._profiles[normalize_mac(mac)]
        profile.rsu_id = rsu_id
        profile.port = port
        profile.ip = ip
        profile.last_seen = timestamp
        profile.intermediate_sighting = False
        profile.location_history.append((rsu_id, port, timestamp))
        return profile

    def mark_intermediate_sighting(self, mac: str) -> None:
        """Record that an intermediate RSU sighting occurred for mac."""
        profile = self._profiles.get(normalize_mac(mac))
        if profile is not None:
            profile.intermediate_sighting = True


class AssociationTable:
    """O(1) hash-table tracking per-MAC RSU association/disassociation events (FR2)."""

    def __init__(self) -> None:
        self._entries: dict[str, AssociationEntry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, mac: str) -> AssociationEntry | None:
        """Return the latest AssociationEntry for mac, or None."""
        return self._entries.get(normalize_mac(mac))

    def record_assoc(self, mac: str, rsu_id: str, t_assoc: float) -> AssociationEntry:
        """Record that mac associated with rsu_id at t_assoc."""
        entry = AssociationEntry(rsu_id=rsu_id, t_assoc=t_assoc, t_disassoc=None)
        self._entries[normalize_mac(mac)] = entry
        return entry

    def record_disassoc(self, mac: str, rsu_id: str, t_disassoc: float) -> AssociationEntry:
        """Record that mac disassociated from rsu_id at t_disassoc."""
        key = normalize_mac(mac)
        existing = self._entries.get(key)
        if existing is not None and existing.rsu_id == rsu_id:
            existing.t_disassoc = t_disassoc
            return existing
        entry = AssociationEntry(rsu_id=rsu_id, t_assoc=t_disassoc, t_disassoc=t_disassoc)
        self._entries[key] = entry
        return entry


class DHCPBindingTable:
    """O(1) hash-table tracking recent valid DHCP IP-MAC bindings (FR6)."""

    def __init__(self) -> None:
        self._bindings: dict[str, DHCPBindingEntry] = {}

    def __len__(self) -> int:
        return len(self._bindings)

    def record_binding(self, mac: str, ip: str, timestamp: float) -> DHCPBindingEntry:
        """Record a validated DHCP ACK binding (mac -> ip) at timestamp."""
        key = normalize_mac(mac)
        entry = DHCPBindingEntry(mac=key, ip=ip, timestamp=timestamp)
        self._bindings[key] = entry
        return entry

    def get(self, mac: str) -> DHCPBindingEntry | None:
        """Return the latest DHCPBindingEntry for mac, or None."""
        return self._bindings.get(normalize_mac(mac))

    def has_valid_binding(self, mac: str, ip: str, t_c: float, delta_d: float) -> bool:
        """Return True iff a valid DHCP binding for (mac, ip) occurred within [t_c - delta_d, t_c]."""
        entry = self.get(mac)
        if entry is None or entry.ip != ip:
            return False
        return 0.0 <= (t_c - entry.timestamp) <= delta_d


class PendingRecheckTable:
    """O(1) hash-table storing claims awaiting single re-check (FR8, FR10)."""

    def __init__(self) -> None:
        self._pending: dict[str, PendingRecheckEntry] = {}

    def __len__(self) -> int:
        return len(self._pending)

    def __contains__(self, mac: str) -> bool:
        return normalize_mac(mac) in self._pending

    def add(self, entry: PendingRecheckEntry) -> None:
        """Store or replace a pending re-check entry for entry.claim.mac."""
        self._pending[normalize_mac(entry.claim.mac)] = entry

    def get(self, mac: str) -> PendingRecheckEntry | None:
        """Return the pending re-check entry for mac, or None."""
        return self._pending.get(normalize_mac(mac))

    def pop(self, mac: str) -> PendingRecheckEntry | None:
        """Remove and return the pending re-check entry for mac, or None."""
        return self._pending.pop(normalize_mac(mac), None)

    def due_entries(self, now: float) -> list[PendingRecheckEntry]:
        """Return all pending entries whose due_at <= now."""
        return [entry for entry in self._pending.values() if entry.due_at <= now]
