"""Unit tests for O(1) core data structures in mahlv.core.tables."""

from __future__ import annotations

import pytest

from mahlv.core.models import HostEvent, PendingRecheckEntry, normalize_mac
from mahlv.core.tables import (
    AssociationTable,
    DHCPBindingTable,
    HostProfileStore,
    PendingRecheckTable,
)


def test_normalize_mac() -> None:
    assert normalize_mac(" AA:BB:CC:DD:EE:FF ") == "aa:bb:cc:dd:ee:ff"
    with pytest.raises(ValueError):
        normalize_mac("   ")


def test_host_profile_store_crud() -> None:
    store = HostProfileStore()
    ev = HostEvent("AA:BB:CC:00:00:01", "10.0.0.1", "rsu1", 1, 100.0)
    profile = store.register(ev)

    assert len(store) == 1
    assert "aa:bb:cc:00:00:01" in store
    assert profile.rsu_id == "rsu1"
    assert profile.location_history == [("rsu1", 1, 100.0)]

    store.update_refresh("AA:BB:CC:00:00:01", 105.0)
    assert store.get("aa:bb:cc:00:00:01").last_seen == 105.0

    # Out-of-order older refresh should not regress last_seen
    store.update_refresh("aa:bb:cc:00:00:01", 102.0)
    assert store.get("aa:bb:cc:00:00:01").last_seen == 105.0

    store.mark_intermediate_sighting("aa:bb:cc:00:00:01")
    assert store.get("aa:bb:cc:00:00:01").intermediate_sighting is True

    store.update_location("aa:bb:cc:00:00:01", "rsu2", 2, "10.0.0.1", 112.0)
    updated = store.get("aa:bb:cc:00:00:01")
    assert updated.rsu_id == "rsu2"
    assert updated.port == 2
    assert updated.intermediate_sighting is False
    assert len(updated.location_history) == 2


def test_association_table() -> None:
    table = AssociationTable()
    assert table.get("aa:bb:cc:00:00:01") is None

    table.record_assoc("AA:BB:CC:00:00:01", "rsu1", 10.0)
    entry = table.get("aa:bb:cc:00:00:01")
    assert entry is not None
    assert entry.rsu_id == "rsu1"
    assert entry.t_disassoc is None

    table.record_disassoc("aa:bb:cc:00:00:01", "rsu1", 15.0)
    assert table.get("aa:bb:cc:00:00:01").t_disassoc == 15.0

    # Disassoc from a different RSU creates/updates entry for that RSU
    table.record_disassoc("aa:bb:cc:00:00:01", "rsu2", 20.0)
    assert table.get("aa:bb:cc:00:00:01").rsu_id == "rsu2"
    assert table.get("aa:bb:cc:00:00:01").t_disassoc == 20.0


def test_dhcp_binding_table() -> None:
    table = DHCPBindingTable()
    assert table.has_valid_binding("aa:bb:cc:00:00:01", "10.0.0.2", 100.0, 5.0) is False

    table.record_binding("AA:BB:CC:00:00:01", "10.0.0.2", 97.0)
    # Within delta_d = 5.0
    assert table.has_valid_binding("aa:bb:cc:00:00:01", "10.0.0.2", 100.0, 5.0) is True
    # Boundary exact delta_d
    assert table.has_valid_binding("aa:bb:cc:00:00:01", "10.0.0.2", 102.0, 5.0) is True
    # Stale > delta_d
    assert table.has_valid_binding("aa:bb:cc:00:00:01", "10.0.0.2", 102.1, 5.0) is False
    # Wrong IP
    assert table.has_valid_binding("aa:bb:cc:00:00:01", "10.0.0.3", 100.0, 5.0) is False
    # Claim earlier than DHCP timestamp
    assert table.has_valid_binding("aa:bb:cc:00:00:01", "10.0.0.2", 96.0, 5.0) is False


def test_pending_recheck_table() -> None:
    table = PendingRecheckTable()
    claim1 = HostEvent("aa:bb:cc:00:00:01", "10.0.0.1", "rsu2", 1, 10.0)
    claim2 = HostEvent("aa:bb:cc:00:00:02", "10.0.0.2", "rsu3", 1, 11.0)

    table.add(PendingRecheckEntry(claim=claim1, initial_score=0.25, scheduled_at=10.0, due_at=10.5))
    table.add(PendingRecheckEntry(claim=claim2, initial_score=0.30, scheduled_at=11.0, due_at=11.5))

    assert len(table) == 2
    assert "AA:BB:CC:00:00:01" in table
    assert len(table.due_entries(10.5)) == 1
    assert len(table.due_entries(11.5)) == 2

    popped = table.pop("aa:bb:cc:00:00:01")
    assert popped is not None
    assert popped.initial_score == 0.25
    assert "aa:bb:cc:00:00:01" not in table
