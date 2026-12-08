"""Unit tests for ClaimDetector (FR1)."""

from __future__ import annotations

from mahlv.core.claim_detector import ClaimDetector
from mahlv.core.models import ClaimType, HostEvent
from mahlv.core.tables import HostProfileStore


def test_claim_detector_new_refresh_migration() -> None:
    store = HostProfileStore()
    detector = ClaimDetector(store)

    # 1. NEW_HOST
    ev1 = HostEvent("aa:bb:cc:00:00:01", "10.0.0.1", "rsu1", 1, 10.0)
    ctype1, prof1 = detector.detect(ev1)
    assert ctype1 == ClaimType.NEW_HOST
    assert prof1.rsu_id == "rsu1"
    assert prof1.port == 1
    assert prof1.last_seen == 10.0

    # 2. REFRESH (same RSU and port)
    ev2 = HostEvent("AA:BB:CC:00:00:01", "10.0.0.1", "rsu1", 1, 15.0)
    ctype2, prof2 = detector.detect(ev2)
    assert ctype2 == ClaimType.REFRESH
    assert prof2.last_seen == 15.0

    # 3. MIGRATION_CLAIM (different port on same RSU)
    ev3 = HostEvent("aa:bb:cc:00:00:01", "10.0.0.1", "rsu1", 2, 16.0)
    ctype3, prof3 = detector.detect(ev3)
    assert ctype3 == ClaimType.MIGRATION_CLAIM
    # Profile must remain unchanged until verified
    assert prof3.rsu_id == "rsu1"
    assert prof3.port == 1
    assert prof3.last_seen == 15.0

    # 4. MIGRATION_CLAIM (different RSU)
    ev4 = HostEvent("aa:bb:cc:00:00:01", "10.0.0.1", "rsu2", 1, 20.0)
    ctype4, prof4 = detector.detect(ev4)
    assert ctype4 == ClaimType.MIGRATION_CLAIM
    assert prof4.rsu_id == "rsu1"
    assert prof4.port == 1
