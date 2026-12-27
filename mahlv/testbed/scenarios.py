"""Trace-level vehicular mobility and adversarial scenario simulator (A1-A4)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum

from mahlv.core.engine import MAHLVEngine
from mahlv.core.models import DecisionType, HostEvent
from mahlv.core.signals import StubARPProbeProvider, StubFlowStatsProvider
from mahlv.testbed.topology import TopologySpec


class ScenarioKind(str, Enum):
    """Ground-truth label for a simulated migration claim."""

    BENIGN = "BENIGN"
    A1_NAIVE = "A1_NAIVE"
    A2_TIMING_AWARE = "A2_TIMING_AWARE"
    A3_NEIGHBOUR_RSU = "A3_NEIGHBOUR_RSU"
    A4_VICTIM_SUPPRESSION = "A4_VICTIM_SUPPRESSION"


@dataclass(frozen=True)
class TraceStep:
    """A single labeled claim scenario with control-plane side-state."""

    kind: ScenarioKind
    initial_event: HostEvent
    claim_event: HostEvent
    disassoc_time: float | None
    arp_reply_at_old: bool
    old_port_packet_delta: int
    dhcp_binding_ip: str | None = None


@dataclass(frozen=True)
class EvaluationMetrics:
    """Classification, latency, and memory metrics over a simulated trace."""

    total_claims: int
    tp: int
    fp: int
    tn: int
    fn: int
    recheck_count: int
    mean_latency_ms: float
    p99_latency_ms: float = 0.0
    peak_memory_kb: float = 0.0
    probes_per_claim: float = 1.0
    cpu_time_ms: float = 0.0

    @property
    def detection_rate(self) -> float:
        positives = self.tp + self.fn
        return self.tp / positives if positives else 0.0

    @property
    def false_positive_rate(self) -> float:
        negatives = self.tn + self.fp
        return self.fp / negatives if negatives else 0.0

    @property
    def precision(self) -> float:
        predicted_pos = self.tp + self.fp
        return self.tp / predicted_pos if predicted_pos else 0.0

    @property
    def f1_score(self) -> float:
        p = self.precision
        r = self.detection_rate
        return (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0


def generate_scenario_trace(
    spec: TopologySpec,
    *,
    num_benign: int = 20,
    attacks_per_type: int = 5,
    v_max: float = 30.0,
    seed: int = 42,
) -> list[TraceStep]:
    """Generate a reproducible trace of benign handoffs and A1-A4 attack claims."""
    rng = random.Random(seed)
    rsu_ids = list(spec.rsu_coordinates.keys())
    steps: list[TraceStep] = []
    host_counter = 1
    base_time = 1000.0

    def next_mac_ip() -> tuple[str, str]:
        nonlocal host_counter
        idx = host_counter
        host_counter += 1
        mac = f"02:00:00:00:{(idx >> 8) & 0xFF:02x}:{idx & 0xFF:02x}"
        ip = f"10.0.{(idx >> 8) & 0xFF}.{idx & 0xFF}"
        return mac, ip

    # 1. Benign handoffs between adjacent RSUs
    for i in range(num_benign):
        mac, ip = next_mac_ip()
        src_idx = i % (len(rsu_ids) - 1)
        src_rsu = rsu_ids[src_idx]
        dst_rsu = rsu_ids[src_idx + 1]
        x1, y1 = spec.rsu_coordinates[src_rsu]
        x2, y2 = spec.rsu_coordinates[dst_rsu]
        dist = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        speed = rng.uniform(0.4 * v_max, 0.9 * v_max)
        dt = max(dist / speed, 1.0)
        t0 = base_time + i * 20.0
        t_claim = t0 + dt
        steps.append(
            TraceStep(
                kind=ScenarioKind.BENIGN,
                initial_event=HostEvent(mac, ip, src_rsu, 1, t0),
                claim_event=HostEvent(mac, ip, dst_rsu, 1, t_claim),
                disassoc_time=t_claim - 0.5,
                arp_reply_at_old=False,
                old_port_packet_delta=0,
            )
        )

    # 2. A1 Naive: distant RSU jump in 0.5s, victim active
    for i in range(attacks_per_type):
        mac, ip = next_mac_ip()
        src_rsu = rsu_ids[0]
        dst_rsu = rsu_ids[-1]
        t0 = base_time + 500.0 + i * 10.0
        steps.append(
            TraceStep(
                kind=ScenarioKind.A1_NAIVE,
                initial_event=HostEvent(mac, ip, src_rsu, 1, t0),
                claim_event=HostEvent(mac, ip, dst_rsu, 2, t0 + 0.5),
                disassoc_time=None,
                arp_reply_at_old=True,
                old_port_packet_delta=12,
            )
        )

    # 3. A2 Timing-aware (Table III): victim silent (r2=0, r4=0), distant RSU (r3=1), r1=1
    for i in range(attacks_per_type):
        mac, ip = next_mac_ip()
        src_rsu = rsu_ids[0]
        dst_rsu = rsu_ids[min(2, len(rsu_ids) - 1)]
        t0 = base_time + 700.0 + i * 20.0
        steps.append(
            TraceStep(
                kind=ScenarioKind.A2_TIMING_AWARE,
                initial_event=HostEvent(mac, ip, src_rsu, 1, t0),
                claim_event=HostEvent(mac, ip, dst_rsu, 2, t0 + 2.0),
                disassoc_time=None,
                arp_reply_at_old=False,
                old_port_packet_delta=0,
            )
        )

    # 4. A3 Neighbour-RSU (Table III): adjacent RSU plausible speed (r3=0), r1=1, r2=1, r4=1
    for i in range(attacks_per_type):
        mac, ip = next_mac_ip()
        src_idx = i % (len(rsu_ids) - 1)
        src_rsu = rsu_ids[src_idx]
        dst_rsu = rsu_ids[src_idx + 1]
        t0 = base_time + 900.0 + i * 15.0
        steps.append(
            TraceStep(
                kind=ScenarioKind.A3_NEIGHBOUR_RSU,
                initial_event=HostEvent(mac, ip, src_rsu, 1, t0),
                claim_event=HostEvent(mac, ip, dst_rsu, 2, t0 + 10.0),
                disassoc_time=None,
                arp_reply_at_old=True,
                old_port_packet_delta=8,
            )
        )

    # 5. A4 Victim suppression (Table III): victim disassoc (r1=0), silent (r2=0, r4=0), r3=1 & r5=1
    for i in range(attacks_per_type):
        mac, ip = next_mac_ip()
        src_rsu = rsu_ids[0]
        dst_rsu = rsu_ids[-1]
        t0 = base_time + 1100.0 + i * 15.0
        t_claim = t0 + 1.0
        steps.append(
            TraceStep(
                kind=ScenarioKind.A4_VICTIM_SUPPRESSION,
                initial_event=HostEvent(mac, ip, src_rsu, 1, t0),
                claim_event=HostEvent(mac, "10.0.0.250", dst_rsu, 2, t_claim),
                disassoc_time=t_claim - 0.5,
                arp_reply_at_old=False,
                old_port_packet_delta=0,
            )
        )

    return steps


def evaluate_trace_on_engine(
    engine: MAHLVEngine,
    arp: StubARPProbeProvider,
    flow: StubFlowStatsProvider,
    trace: list[TraceStep],
) -> EvaluationMetrics:
    """Replay a TraceStep list through MAHLVEngine and compute detection metrics."""
    tp = fp = tn = fn = recheck_count = 0
    latencies: list[float] = []

    for step in trace:
        mac = step.initial_event.mac
        engine.process_event(step.initial_event)
        engine.record_association(mac, step.initial_event.rsu_id, step.initial_event.timestamp)

        if step.disassoc_time is not None:
            engine.record_disassociation(mac, step.initial_event.rsu_id, step.disassoc_time)
        if step.dhcp_binding_ip is not None:
            engine.record_dhcp_binding(mac, step.dhcp_binding_ip, step.claim_event.timestamp - 0.5)

        arp.set_reply(mac, step.arp_reply_at_old)
        flow.set_packet_delta(mac, step.old_port_packet_delta)

        res = engine.process_event(step.claim_event)
        latencies.append(res.latency_ms)

        decision = res.decision
        if decision == DecisionType.RECHECK:
            recheck_count += 1
            recheck_res = engine.process_recheck(
                mac,
                step.claim_event.timestamp + engine.config.windows.delta_r,
            )
            if recheck_res is not None:
                decision = recheck_res.decision

        is_attack = step.kind != ScenarioKind.BENIGN
        blocked = decision in (DecisionType.REJECT, DecisionType.REJECT_SHORT)

        if is_attack and blocked:
            tp += 1
        elif is_attack and not blocked:
            fn += 1
        elif not is_attack and blocked:
            fp += 1
        else:
            tn += 1

    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    sorted_lat = sorted(latencies)
    p99_idx = min(len(sorted_lat) - 1, int(0.99 * len(sorted_lat))) if sorted_lat else 0
    p99_lat = sorted_lat[p99_idx] if sorted_lat else 0.0
    probes_per_claim = (len(trace) + recheck_count) / len(trace) if trace else 0.0
    return EvaluationMetrics(
        total_claims=len(trace),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        recheck_count=recheck_count,
        mean_latency_ms=mean_lat,
        p99_latency_ms=p99_lat,
        probes_per_claim=probes_per_claim,
    )
