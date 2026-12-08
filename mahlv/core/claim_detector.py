"""Claim detection logic for classifying incoming host location events (FR1)."""

from __future__ import annotations

from mahlv.core.models import ClaimType, HostEvent, HostProfile
from mahlv.core.tables import HostProfileStore


class ClaimDetector:
    """Classifies incoming HostEvent into NEW_HOST, REFRESH, or MIGRATION_CLAIM."""

    def __init__(self, profile_store: HostProfileStore) -> None:
        self._store = profile_store

    def detect(self, event: HostEvent) -> tuple[ClaimType, HostProfile]:
        """Classify event and update profile store for NEW_HOST / REFRESH.

        For MIGRATION_CLAIM, the existing profile is returned unchanged so
        unverified claims never overwrite the trusted location.
        """
        profile = self._store.get(event.mac)
        if profile is None:
            new_profile = self._store.register(event)
            return ClaimType.NEW_HOST, new_profile

        if (event.rsu_id, event.port) == (profile.rsu_id, profile.port):
            updated = self._store.update_refresh(event.mac, event.timestamp)
            return ClaimType.REFRESH, updated

        return ClaimType.MIGRATION_CLAIM, profile
