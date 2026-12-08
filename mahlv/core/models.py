"""Core data models for MAHLV verification engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


def normalize_mac(mac: str) -> str:
    """Normalize a MAC address to lowercase colon-separated form."""
    cleaned = mac.strip().lower()
    if not cleaned:
        raise ValueError("MAC address must be non-empty.")
    return cleaned


class ClaimType(str, Enum):
    """Classification of an incoming host location event (FR1)."""

    NEW_HOST = "NEW_HOST"
    REFRESH = "REFRESH"
    MIGRATION_CLAIM = "MIGRATION_CLAIM"


class DecisionType(str, Enum):
    """Verification outcome for a migration claim (FR8, FR10)."""

    ACCEPT = "ACCEPT"
    RECHECK = "RECHECK"
    REJECT = "REJECT"
    REJECT_SHORT = "REJECT_SHORT"


@dataclass(frozen=True)
class HostEvent:
    """Incoming host location event (mac, ip, rsu_id, port, timestamp)."""

    mac: str
    ip: str
    rsu_id: str
    port: int
    timestamp: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "mac", normalize_mac(self.mac))


@dataclass
class HostProfile:
    """Verified profile state for a known host (O(1) store entry)."""

    mac: str
    ip: str
    rsu_id: str
    port: int
    first_seen: float
    last_seen: float
    intermediate_sighting: bool = False
    location_history: list[tuple[str, int, float]] = field(default_factory=list)


@dataclass
class AssociationEntry:
    """Per-MAC wireless/RSU association state (FR2)."""

    rsu_id: str
    t_assoc: float
    t_disassoc: float | None = None


@dataclass(frozen=True)
class DHCPBindingEntry:
    """Validated DHCP IP-to-MAC binding record (FR6)."""

    mac: str
    ip: str
    timestamp: float


@dataclass(frozen=True)
class PendingRecheckEntry:
    """Pending re-check state for an uncertain migration claim (FR8, FR10)."""

    claim: HostEvent
    initial_score: float
    scheduled_at: float
    due_at: float


@dataclass(frozen=True)
class SignalScores:
    """Individual verification signal scores r1..r5 in [0.0, 1.0]."""

    r1: float
    r2: float
    r3: float
    r4: float
    r5: float

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        """Return signals in order (r1, r2, r3, r4, r5)."""
        return (self.r1, self.r2, self.r3, self.r4, self.r5)


@dataclass(frozen=True)
class VerificationResult:
    """Full output of processing a HostEvent."""

    claim_type: ClaimType
    decision: DecisionType | None
    score: float | None
    tau_low: float | None
    tau_high: float | None
    signals: SignalScores | None
    latency_ms: float
