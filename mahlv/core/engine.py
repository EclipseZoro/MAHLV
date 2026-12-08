"""End-to-end controller-agnostic MAHLV verification engine (FR1-FR12, NFR1, NFR8)."""

from __future__ import annotations

import time

from mahlv.core.claim_detector import ClaimDetector
from mahlv.core.config import MAHLVConfig
from mahlv.core.fusion import ScoreFusion
from mahlv.core.logger import DecisionLogger
from mahlv.core.models import (
    ClaimType,
    DecisionType,
    HostEvent,
    HostProfile,
    PendingRecheckEntry,
    SignalScores,
    VerificationResult,
)
from mahlv.core.signals import (
    ARPProbeProvider,
    FlowStatsProvider,
    StubARPProbeProvider,
    StubFlowStatsProvider,
    compute_r1_association_consistency,
    compute_r3_kinematic_plausibility,
    compute_r5_binding_consistency,
)
from mahlv.core.tables import (
    AssociationTable,
    DHCPBindingTable,
    HostProfileStore,
    PendingRecheckTable,
)
from mahlv.core.thresholds import AdaptiveThresholdManager


class MAHLVEngine:
    """Orchestrates claim detection, signal evaluation, fusion, and adaptive decisions."""

    def __init__(
        self,
        config: MAHLVConfig,
        arp_provider: ARPProbeProvider | None = None,
        flow_provider: FlowStatsProvider | None = None,
        decision_logger: DecisionLogger | None = None,
    ) -> None:
        self.config = config
        self.profile_store = HostProfileStore()
        self.assoc_table = AssociationTable()
        self.dhcp_table = DHCPBindingTable()
        self.pending_rechecks = PendingRecheckTable()

        self.claim_detector = ClaimDetector(self.profile_store)
        self.fusion = ScoreFusion(config.weights)
        self.threshold_manager = AdaptiveThresholdManager(config.thresholds)

        self.arp_provider: ARPProbeProvider = arp_provider or StubARPProbeProvider()
        self.flow_provider: FlowStatsProvider = flow_provider or StubFlowStatsProvider()
        self.logger: DecisionLogger = decision_logger or DecisionLogger(None)

    def record_association(self, mac: str, rsu_id: str, timestamp: float) -> None:
        """Record a wireless association event for a host."""
        self.assoc_table.record_assoc(mac, rsu_id, timestamp)

    def record_disassociation(self, mac: str, rsu_id: str, timestamp: float) -> None:
        """Record a wireless disassociation event for a host."""
        self.assoc_table.record_disassoc(mac, rsu_id, timestamp)

    def record_dhcp_binding(self, mac: str, ip: str, timestamp: float) -> None:
        """Record a validated DHCP ACK IP-MAC binding."""
        self.dhcp_table.record_binding(mac, ip, timestamp)

    def record_intermediate_sighting(self, mac: str) -> None:
        """Mark that an intermediate RSU sighting occurred for mac."""
        self.profile_store.mark_intermediate_sighting(mac)

    def _evaluate_signals(self, profile: HostProfile, claim: HostEvent) -> SignalScores:
        win = self.config.windows
        kin = self.config.kinematics

        r1 = compute_r1_association_consistency(
            profile=profile,
            claim=claim,
            assoc_table=self.assoc_table,
            delta_a=win.delta_a,
        )
        r2 = self.arp_provider.probe(
            mac=profile.mac,
            ip=profile.ip,
            old_rsu=profile.rsu_id,
            old_port=profile.port,
            timeout=win.T_p,
        )
        r3 = compute_r3_kinematic_plausibility(
            profile=profile,
            claim=claim,
            rsu_coordinates=self.config.rsu_coordinates,
            v_max=kin.v_max,
            R_c=kin.R_c,
            rho=kin.rho,
        )
        r4 = self.flow_provider.check_continuity(
            mac=profile.mac,
            old_rsu=profile.rsu_id,
            old_port=profile.port,
            n_min=win.n_min,
            delta_f=win.delta_f,
        )
        r5 = compute_r5_binding_consistency(
            profile=profile,
            claim=claim,
            dhcp_table=self.dhcp_table,
            delta_d=win.delta_d,
        )
        return SignalScores(r1=r1, r2=r2, r3=r3, r4=r4, r5=r5)

    def process_event(self, event: HostEvent) -> VerificationResult:
        """Process an incoming HostEvent through FR1-FR11."""
        t_start = time.perf_counter()
        claim_type, profile = self.claim_detector.detect(event)

        if claim_type in (ClaimType.NEW_HOST, ClaimType.REFRESH):
            latency_ms = (time.perf_counter() - t_start) * 1000.0
            return VerificationResult(
                claim_type=claim_type,
                decision=None,
                score=None,
                tau_low=None,
                tau_high=None,
                signals=None,
                latency_ms=latency_ms,
            )

        old_loc = (profile.rsu_id, profile.port)
        new_loc = (event.rsu_id, event.port)

        signals = self._evaluate_signals(profile, event)
        score = self.fusion.fuse(signals)
        tau_low, tau_high = self.threshold_manager.get_thresholds()

        if score < tau_low:
            decision = DecisionType.ACCEPT
            self.profile_store.update_location(
                mac=event.mac,
                rsu_id=event.rsu_id,
                port=event.port,
                ip=event.ip,
                timestamp=event.timestamp,
            )
            self.threshold_manager.update(score)
        elif score < tau_high:
            decision = DecisionType.RECHECK
            entry = PendingRecheckEntry(
                claim=event,
                initial_score=score,
                scheduled_at=event.timestamp,
                due_at=event.timestamp + self.config.windows.delta_r,
            )
            self.pending_rechecks.add(entry)
        else:
            decision = DecisionType.REJECT

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        self.logger.log_decision(
            timestamp=event.timestamp,
            mac=event.mac,
            old_loc=old_loc,
            new_loc=new_loc,
            signals=signals,
            score=score,
            tau_low=tau_low,
            tau_high=tau_high,
            decision=decision,
            latency_ms=latency_ms,
        )
        return VerificationResult(
            claim_type=claim_type,
            decision=decision,
            score=score,
            tau_low=tau_low,
            tau_high=tau_high,
            signals=signals,
            latency_ms=latency_ms,
        )

    def process_recheck(self, mac: str, eval_timestamp: float) -> VerificationResult | None:
        """Execute the single scheduled re-check for a pending MAC (FR10)."""
        pending = self.pending_rechecks.pop(mac)
        if pending is None:
            return None

        profile = self.profile_store.get(mac)
        if profile is None:
            return None

        t_start = time.perf_counter()
        eval_claim = HostEvent(
            mac=pending.claim.mac,
            ip=pending.claim.ip,
            rsu_id=pending.claim.rsu_id,
            port=pending.claim.port,
            timestamp=eval_timestamp,
        )

        old_loc = (profile.rsu_id, profile.port)
        new_loc = (eval_claim.rsu_id, eval_claim.port)

        signals = self._evaluate_signals(profile, eval_claim)
        score = self.fusion.fuse(signals)
        tau_low, tau_high = self.threshold_manager.get_thresholds()

        if score < tau_low:
            decision = DecisionType.ACCEPT
            self.profile_store.update_location(
                mac=eval_claim.mac,
                rsu_id=eval_claim.rsu_id,
                port=eval_claim.port,
                ip=eval_claim.ip,
                timestamp=eval_timestamp,
            )
            self.threshold_manager.update(score)
        else:
            decision = DecisionType.REJECT_SHORT

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        self.logger.log_decision(
            timestamp=eval_timestamp,
            mac=eval_claim.mac,
            old_loc=old_loc,
            new_loc=new_loc,
            signals=signals,
            score=score,
            tau_low=tau_low,
            tau_high=tau_high,
            decision=decision,
            latency_ms=latency_ms,
        )
        return VerificationResult(
            claim_type=ClaimType.MIGRATION_CLAIM,
            decision=decision,
            score=score,
            tau_low=tau_low,
            tau_high=tau_high,
            signals=signals,
            latency_ms=latency_ms,
        )

    def process_due_rechecks(self, now: float) -> list[VerificationResult]:
        """Evaluate all pending re-checks whose due_at <= now."""
        due = self.pending_rechecks.due_entries(now)
        results: list[VerificationResult] = []
        for entry in due:
            res = self.process_recheck(entry.claim.mac, eval_timestamp=now)
            if res is not None:
                results.append(res)
        return results
