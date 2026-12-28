"""Experiments E1-E6, weight/signal ablations, and 10-seed Section VIII protocol."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import socket
import struct
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from mahlv.core.config import MAHLVConfig, ThresholdsConfig, WeightsConfig
from mahlv.core.engine import MAHLVEngine
from mahlv.core.logger import DecisionLogger
from mahlv.core.models import DecisionType, HostEvent
from mahlv.core.signals import StubARPProbeProvider, StubFlowStatsProvider
from mahlv.eval.baselines import (
    GaoXuBaseline,
    RandomForestBaseline,
    SecureBinderBaseline,
    TopoGuardBaseline,
)
from mahlv.pox_app.mahlv_pox_app import MAHLVPoxCore
from mahlv.ryu_app.packet_utils import ARP_OP_REPLY, ETHERTYPE_IPV4
from mahlv.testbed.scenarios import (
    EvaluationMetrics,
    ScenarioKind,
    TraceStep,
    evaluate_trace_on_engine,
    generate_scenario_trace,
)
from mahlv.testbed.topology import generate_highway_topology, topology_to_mahlv_config

DEFAULT_SEEDS: tuple[int, ...] = tuple(range(200, 210))  # 10 fresh held-out seeds


@dataclass(frozen=True)
class ExperimentRow:
    """Single-seed result row (used by legacy E1/E4/E6 endpoints)."""

    experiment: str
    variant: str
    total_claims: int
    tp: int
    fp: int
    tn: int
    fn: int
    detection_rate: float
    false_positive_rate: float
    mean_latency_ms: float


@dataclass(frozen=True)
class AggregatedExperimentRow:
    """10-seed aggregated result row with 95% confidence intervals (Section VIII-B)."""

    experiment: str
    variant: str
    num_seeds: int
    tpr_mean: float
    tpr_ci95: float
    fpr_mean: float
    fpr_ci95: float
    precision_mean: float
    precision_ci95: float
    f1_mean: float
    f1_ci95: float
    mean_latency_ms: float
    p99_latency_ms: float
    peak_memory_kb: float
    recheck_mean: float = 0.0
    probes_per_claim_mean: float = 1.0
    cpu_time_ms: float = 0.0


@dataclass(frozen=True)
class ROCPRPoint:
    """Single threshold point on the ROC / Precision-Recall curve."""

    threshold: float
    tpr_mean: float
    fpr_mean: float
    precision_mean: float
    f1_mean: float


def _mean_and_ci95(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    sd = math.sqrt(max(0.0, var))
    # Student-t critical value for 95% CI (2.262 for n=10, 1.96 for n>=30)
    t_crit = 2.262 if n <= 10 else 1.96
    return mean, t_crit * sd / math.sqrt(n)


def _aggregate_metrics(
    experiment: str,
    variant: str,
    runs: list[EvaluationMetrics],
) -> AggregatedExperimentRow:
    tpr_m, tpr_ci = _mean_and_ci95([m.detection_rate for m in runs])
    fpr_m, fpr_ci = _mean_and_ci95([m.false_positive_rate for m in runs])
    prec_m, prec_ci = _mean_and_ci95([m.precision for m in runs])
    f1_m, f1_ci = _mean_and_ci95([m.f1_score for m in runs])
    lat_m, _ = _mean_and_ci95([m.mean_latency_ms for m in runs])
    p99_m, _ = _mean_and_ci95([m.p99_latency_ms for m in runs])
    mem_m, _ = _mean_and_ci95([m.peak_memory_kb for m in runs])
    rec_m, _ = _mean_and_ci95([float(m.recheck_count) for m in runs])
    prb_m, _ = _mean_and_ci95([m.probes_per_claim for m in runs])
    cpu_m, _ = _mean_and_ci95([m.cpu_time_ms for m in runs])

    return AggregatedExperimentRow(
        experiment=experiment,
        variant=variant,
        num_seeds=len(runs),
        tpr_mean=round(tpr_m, 4),
        tpr_ci95=round(tpr_ci, 4),
        fpr_mean=round(fpr_m, 4),
        fpr_ci95=round(fpr_ci, 4),
        precision_mean=round(prec_m, 4),
        precision_ci95=round(prec_ci, 4),
        f1_mean=round(f1_m, 4),
        f1_ci95=round(f1_ci, 4),
        mean_latency_ms=round(lat_m, 4),
        p99_latency_ms=round(p99_m, 4),
        peak_memory_kb=round(mem_m, 2),
        recheck_mean=round(rec_m, 2),
        probes_per_claim_mean=round(prb_m, 4),
        cpu_time_ms=round(cpu_m, 4),
    )


def _to_row(experiment: str, variant: str, m: EvaluationMetrics) -> ExperimentRow:
    return ExperimentRow(
        experiment=experiment,
        variant=variant,
        total_claims=m.total_claims,
        tp=m.tp,
        fp=m.fp,
        tn=m.tn,
        fn=m.fn,
        detection_rate=round(m.detection_rate, 4),
        false_positive_rate=round(m.false_positive_rate, 4),
        mean_latency_ms=round(m.mean_latency_ms, 4),
    )


def _eval_mahlv(
    trace: list[TraceStep],
    cfg: MAHLVConfig,
    *,
    measure_memory: bool = False,
    delayed_benign_indices: set[int] | None = None,
) -> EvaluationMetrics:
    arp = StubARPProbeProvider()
    flow = StubFlowStatsProvider()

    if measure_memory:
        tracemalloc.start()

    cpu_start = time.process_time()
    engine = MAHLVEngine(cfg, arp_provider=arp, flow_provider=flow)
    tp = fp = tn = fn = recheck_count = 0
    latencies: list[float] = []
    delayed_set = delayed_benign_indices or set()

    for idx, step in enumerate(trace):
        mac = step.initial_event.mac
        engine.process_event(step.initial_event)
        engine.record_association(mac, step.initial_event.rsu_id, step.initial_event.timestamp)

        is_delayed_benign = idx in delayed_set and step.kind == ScenarioKind.BENIGN
        if not is_delayed_benign and step.disassoc_time is not None:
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
            if is_delayed_benign and cfg.windows.delta_r >= 0.2:
                engine.record_disassociation(
                    mac, step.initial_event.rsu_id, step.claim_event.timestamp + 0.2
                )
            rec = engine.process_recheck(mac, step.claim_event.timestamp + cfg.windows.delta_r)
            if rec is not None:
                decision = rec.decision

        is_attack = step.kind != ScenarioKind.BENIGN
        blocked = decision in (DecisionType.REJECT, DecisionType.REJECT_SHORT)
        if is_attack and blocked:
            tp += 1
        elif is_attack:
            fn += 1
        elif blocked:
            fp += 1
        else:
            tn += 1

    cpu_ms = (time.process_time() - cpu_start) * 1000.0
    peak_kb = 0.0
    if measure_memory:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_kb = peak_bytes / 1024.0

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
        peak_memory_kb=peak_kb,
        probes_per_claim=probes_per_claim,
        cpu_time_ms=cpu_ms,
    )


def _apply_shared_mobile_impairments(
    trace: list[TraceStep],
    seed: int,
    delayed_frac: float = 0.20,
    probe_loss_frac: float = 0.30,
    benign_loss_frac: float = 0.04,
    adaptive_evasion_frac: float = 0.20,
    high_speed_benign_frac: float = 0.25,
) -> tuple[list[TraceStep], set[int]]:
    """Inject realistic wireless loss, delayed/lost disassoc, speed-band jitter, and adaptive evasion."""
    rng = random.Random(seed + 999)
    modified: list[TraceStep] = []
    delayed_indices: set[int] = set()

    for idx, step in enumerate(trace):
        if step.kind == ScenarioKind.BENIGN:
            r = rng.random()
            if r < delayed_frac:
                delayed_indices.add(idx)
                modified.append(
                    TraceStep(
                        kind=step.kind,
                        initial_event=step.initial_event,
                        claim_event=step.claim_event,
                        disassoc_time=None,
                        arp_reply_at_old=False,
                        old_port_packet_delta=step.old_port_packet_delta,
                        dhcp_binding_ip=step.dhcp_binding_ip,
                    )
                )
            elif r < delayed_frac + benign_loss_frac:
                modified.append(
                    TraceStep(
                        kind=step.kind,
                        initial_event=step.initial_event,
                        claim_event=HostEvent(
                            step.claim_event.mac,
                            step.claim_event.ip,
                            step.claim_event.rsu_id,
                            step.claim_event.port,
                            step.initial_event.timestamp + 4.0,
                        ),
                        disassoc_time=None,
                        arp_reply_at_old=False,
                        old_port_packet_delta=5,
                        dhcp_binding_ip=step.dhcp_binding_ip,
                    )
                )
            elif r < delayed_frac + benign_loss_frac + high_speed_benign_frac:
                # High-speed benign band (~32-34 m/s -> r3 in [0.07, 0.14], accepted into W)
                # Exercises AdaptiveThresholdManager above tau_floor when k is large
                dt_fast = rng.uniform(7.35, 7.80)  # 250m / dt in [32.0, 34.0] m/s
                t_claim = step.initial_event.timestamp + dt_fast
                modified.append(
                    TraceStep(
                        kind=step.kind,
                        initial_event=step.initial_event,
                        claim_event=HostEvent(
                            step.claim_event.mac,
                            step.claim_event.ip,
                            step.claim_event.rsu_id,
                            step.claim_event.port,
                            t_claim,
                        ),
                        disassoc_time=t_claim - 0.5,
                        arp_reply_at_old=False,
                        old_port_packet_delta=0,
                        dhcp_binding_ip=step.dhcp_binding_ip,
                    )
                )
            else:
                modified.append(step)
        else:
            arp_reply = step.arp_reply_at_old
            if arp_reply and rng.random() < probe_loss_frac:
                arp_reply = False

            claim_ev = step.claim_event
            disassoc_t = step.disassoc_time
            pkt_delta = step.old_port_packet_delta

            if step.kind == ScenarioKind.A2_TIMING_AWARE and rng.random() < adaptive_evasion_frac:
                # Stealthy A2: adjacent RSU + stale/missing disassoc (r1=0.5) -> tests S < tau_low
                claim_ev = HostEvent(
                    step.claim_event.mac,
                    step.claim_event.ip,
                    "rsu2",
                    step.claim_event.port,
                    step.initial_event.timestamp + 10.0,
                )
                disassoc_t = step.initial_event.timestamp + 5.0  # stale > delta_a -> r1=0.5
            elif step.kind == ScenarioKind.A3_NEIGHBOUR_RSU and rng.random() < 0.25:
                # Idle-victim A3 with stale association (r1=0.5, r4=0): r2 (ARP probe) carries detection
                disassoc_t = step.initial_event.timestamp + 5.0  # stale > delta_a -> r1=0.5
                pkt_delta = 0
                arp_reply = True
            elif step.kind == ScenarioKind.A4_VICTIM_SUPPRESSION and rng.random() < adaptive_evasion_frac:
                # Stealthy A4: victim IP reused (r5=0) + moderate speed (r3=0.12)
                claim_ev = HostEvent(
                    step.claim_event.mac,
                    step.initial_event.ip,
                    "rsu2",
                    step.claim_event.port,
                    step.initial_event.timestamp + 7.4,  # v=33.8 m/s -> r3=0.126
                )

            modified.append(
                TraceStep(
                    kind=step.kind,
                    initial_event=step.initial_event,
                    claim_event=claim_ev,
                    disassoc_time=disassoc_t,
                    arp_reply_at_old=arp_reply,
                    old_port_packet_delta=pkt_delta,
                    dhcp_binding_ip=step.dhcp_binding_ip,
                )
            )

    return modified, delayed_indices


# ---------------------------------------------------------------------------
# Single-seed helpers (used by Web UI / existing tests)
# ---------------------------------------------------------------------------

def run_e1_baseline_comparison(seed: int = 42) -> list[ExperimentRow]:
    spec = generate_highway_topology(num_rsus=4, num_stations=50)
    cfg = topology_to_mahlv_config(spec)
    train_trace = generate_scenario_trace(spec, num_benign=25, attacks_per_type=6, seed=seed)
    test_trace = generate_scenario_trace(spec, num_benign=30, attacks_per_type=8, seed=seed + 1)

    rows = [_to_row("E1_COMPARISON", "MAHLV", _eval_mahlv(test_trace, cfg))]
    for baseline in (TopoGuardBaseline(), SecureBinderBaseline(), GaoXuBaseline()):
        rows.append(_to_row("E1_COMPARISON", baseline.name, baseline.evaluate_trace(test_trace, cfg)))

    rf = RandomForestBaseline(n_trees=15, seed=seed)
    rf.fit(train_trace, cfg)
    rows.append(_to_row("E1_COMPARISON", rf.name, rf.evaluate_trace(test_trace, cfg)))
    return rows


def run_e4_delayed_disassoc(seed: int = 42) -> list[ExperimentRow]:
    spec = generate_highway_topology(num_rsus=4, num_stations=50)
    cfg = topology_to_mahlv_config(spec)
    base_trace = generate_scenario_trace(spec, num_benign=20, attacks_per_type=5, seed=seed)
    delayed_trace, delayed_idx = _apply_shared_mobile_impairments(
        base_trace,
        seed=seed,
        delayed_frac=1.0,
        probe_loss_frac=0.0,
        benign_loss_frac=0.0,
        adaptive_evasion_frac=0.0,
        high_speed_benign_frac=0.0,
    )
    mahlv_metrics = _eval_mahlv(delayed_trace, cfg, delayed_benign_indices=delayed_idx)
    b1_metrics = TopoGuardBaseline().evaluate_trace(delayed_trace, cfg)
    return [
        _to_row("E4_DELAYED_DISASSOC", "MAHLV", mahlv_metrics),
        _to_row("E4_DELAYED_DISASSOC", "B1_TopoGuard", b1_metrics),
    ]


def run_e6_weight_ablation(seed: int = 42) -> list[ExperimentRow]:
    spec = generate_highway_topology(num_rsus=4, num_stations=50)
    base_cfg = topology_to_mahlv_config(spec)
    trace = generate_scenario_trace(spec, num_benign=30, attacks_per_type=8, seed=seed)

    weight_profiles: dict[str, WeightsConfig] = {
        "equal_0.20": WeightsConfig(0.20, 0.20, 0.20, 0.20, 0.20),
        "kinematic_heavy": WeightsConfig(0.15, 0.20, 0.35, 0.15, 0.15),
        "probe_flow_heavy": WeightsConfig(0.15, 0.30, 0.15, 0.30, 0.10),
        "ablate_no_r1": WeightsConfig(0.00, 0.25, 0.25, 0.25, 0.25),
        "ablate_no_r2": WeightsConfig(0.25, 0.00, 0.25, 0.25, 0.25),
        "ablate_no_r3": WeightsConfig(0.25, 0.25, 0.00, 0.25, 0.25),
        "ablate_no_r4": WeightsConfig(0.25, 0.25, 0.25, 0.00, 0.25),
        "ablate_no_r5": WeightsConfig(0.25, 0.25, 0.25, 0.25, 0.00),
    }

    rows: list[ExperimentRow] = []
    for label, weights in weight_profiles.items():
        cfg = MAHLVConfig(
            weights=weights,
            kinematics=base_cfg.kinematics,
            windows=base_cfg.windows,
            thresholds=base_cfg.thresholds,
            logging=base_cfg.logging,
            rsu_coordinates=base_cfg.rsu_coordinates,
        )
        rows.append(_to_row("E6_WEIGHT_ABLATION", label, _eval_mahlv(trace, cfg)))
    return rows


def run_all_experiments(
    output_dir: str | Path | None = None,
    seed: int = 42,
) -> list[ExperimentRow]:
    rows: list[ExperimentRow] = []
    rows.extend(run_e1_baseline_comparison(seed=seed))
    rows.extend(run_e4_delayed_disassoc(seed=seed))
    rows.extend(run_e6_weight_ablation(seed=seed))
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        dict_rows = [asdict(r) for r in rows]
        (out / "experiments_summary.json").write_text(json.dumps(dict_rows, indent=2), encoding="utf-8")
        fieldnames = list(ExperimentRow.__dataclass_fields__.keys())
        with (out / "experiments_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(dict_rows)
    return rows


# ---------------------------------------------------------------------------
# 10-Seed Section VIII Statistical Protocol (E1-E6)
# ---------------------------------------------------------------------------

class _MockPoxConn:
    def __init__(self) -> None:
        self.drops = 0

    def send_packet_out(self, port: int, data: bytes) -> None:
        return None

    def send_flow_stats_request(self, port: int, mac: str) -> None:
        return None

    def send_drop_flow_mod(self, in_port: int, mac: str, hard_timeout: int) -> None:
        self.drops += 1


def _make_arp_reply_frame(src_mac: str, src_ip: str) -> bytes:
    mac_hex = src_mac.replace(":", "")
    eth = bytes.fromhex(f"ffffffffffff{mac_hex}0806")
    arp = (
        struct.pack("!HHBBH", 1, ETHERTYPE_IPV4, 6, 4, ARP_OP_REPLY)
        + bytes.fromhex(mac_hex)
        + socket.inet_aton(src_ip)
        + bytes.fromhex("0000000000fe")
        + socket.inet_aton("10.0.0.254")
    )
    return eth + arp


def _eval_pox_controller(
    trace: list[TraceStep],
    cfg: MAHLVConfig,
    delayed_benign_indices: set[int] | None = None,
) -> EvaluationMetrics:
    """Evaluate a trace directly through MAHLVPoxCore (E5 second-controller repeat)."""
    rsu_to_dpid = {rsu_id: idx for idx, rsu_id in enumerate(cfg.rsu_coordinates.keys(), start=1)}
    dpid_to_rsu = {dpid: rsu_id for rsu_id, dpid in rsu_to_dpid.items()}
    pox = MAHLVPoxCore(cfg, dpid_to_rsu=dpid_to_rsu, decision_logger=DecisionLogger(None))
    for dpid in dpid_to_rsu:
        pox.on_connection_up(dpid, _MockPoxConn())

    tp = fp = tn = fn = recheck_count = 0
    latencies: list[float] = []
    delayed_set = delayed_benign_indices or set()

    for idx, step in enumerate(trace):
        mac = step.initial_event.mac
        init_dpid = rsu_to_dpid[step.initial_event.rsu_id]
        pox.on_packet_in(
            init_dpid,
            step.initial_event.port,
            _make_arp_reply_frame(mac, step.initial_event.ip),
            timestamp=step.initial_event.timestamp,
        )
        pox.engine.record_association(mac, step.initial_event.rsu_id, step.initial_event.timestamp)

        is_delayed_benign = idx in delayed_set and step.kind == ScenarioKind.BENIGN
        if not is_delayed_benign and step.disassoc_time is not None:
            pox.engine.record_disassociation(mac, step.initial_event.rsu_id, step.disassoc_time)
        if step.dhcp_binding_ip is not None:
            pox.engine.record_dhcp_binding(mac, step.dhcp_binding_ip, step.claim_event.timestamp - 0.5)

        # Instant simulated ARP probe callback (measures pure controller logic like E1-E4)
        if step.arp_reply_at_old:
            pox.arp_provider.set_send_probe_fn(
                lambda rsu, port, m, ip, _p=pox: _p.arp_provider.record_arp_reply(m, rsu, port)
            )
        else:
            pox.arp_provider.set_send_probe_fn(lambda rsu, port, m, ip: None)

        if step.old_port_packet_delta >= cfg.windows.n_min:
            pox.flow_provider.record_flow_stats(
                mac, step.initial_event.rsu_id, step.initial_event.port, 0, step.claim_event.timestamp - 0.5
            )
            pox.flow_provider.record_flow_stats(
                mac,
                step.initial_event.rsu_id,
                step.initial_event.port,
                step.old_port_packet_delta,
                step.claim_event.timestamp,
            )

        claim_dpid = rsu_to_dpid[step.claim_event.rsu_id]
        res = pox.on_packet_in(
            claim_dpid,
            step.claim_event.port,
            _make_arp_reply_frame(mac, step.claim_event.ip),
            timestamp=step.claim_event.timestamp,
        )
        assert res is not None
        latencies.append(res.latency_ms)
        decision = res.decision
        if decision == DecisionType.RECHECK:
            recheck_count += 1
            if is_delayed_benign and cfg.windows.delta_r >= 0.2:
                pox.engine.record_disassociation(
                    mac, step.initial_event.rsu_id, step.claim_event.timestamp + 0.2
                )
            rec = pox.engine.process_recheck(mac, step.claim_event.timestamp + cfg.windows.delta_r)
            if rec is not None:
                decision = rec.decision

        is_attack = step.kind != ScenarioKind.BENIGN
        blocked = decision in (DecisionType.REJECT, DecisionType.REJECT_SHORT)
        if is_attack and blocked:
            tp += 1
        elif is_attack:
            fn += 1
        elif blocked:
            fp += 1
        else:
            tn += 1

    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    sorted_lat = sorted(latencies)
    p99_idx = min(len(sorted_lat) - 1, int(0.99 * len(sorted_lat))) if sorted_lat else 0
    p99_lat = sorted_lat[p99_idx] if sorted_lat else 0.0
    return EvaluationMetrics(
        total_claims=len(trace),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        recheck_count=recheck_count,
        mean_latency_ms=mean_lat,
        p99_latency_ms=p99_lat,
    )


def run_section8_protocol(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    output_dir: str | Path | None = None,
) -> list[AggregatedExperimentRow]:
    """Run full 10-seed Section VIII evaluation protocol (E1-E6) with 95% CIs."""
    rows: list[AggregatedExperimentRow] = []
    spec4 = generate_highway_topology(num_rsus=4, num_stations=50)
    base4 = topology_to_mahlv_config(spec4)
    cfg4 = MAHLVConfig(
        weights=base4.weights,
        kinematics=base4.kinematics,
        windows=base4.windows,
        thresholds=ThresholdsConfig(N=100, N_0=20, k=2.0, tau_floor=0.35, lambda_ratio=0.5),
        logging=base4.logging,
        rsu_coordinates=base4.rsu_coordinates,
    )
    # Fast T_p for trace replay when POX simulates missed probes
    cfg4_fast = MAHLVConfig(
        weights=cfg4.weights,
        kinematics=cfg4.kinematics,
        windows=cfg4.windows.__class__(
            T_p=1e-6,
            delta_a=cfg4.windows.delta_a,
            delta_f=cfg4.windows.delta_f,
            delta_d=cfg4.windows.delta_d,
            delta_r=cfg4.windows.delta_r,
            n_min=cfg4.windows.n_min,
        ),
        thresholds=cfg4.thresholds,
        logging=cfg4.logging,
        rsu_coordinates=cfg4.rsu_coordinates,
    )

    # E1: Static vs Shared-Interface Mobile (B1-B4 + MAHLV) - 150 benign + 120 attack = 270 claims/run
    for mode_name, use_impairments in (("E1_STATIC", False), ("E1_SHARED_MOBILE", True)):
        buckets: dict[str, list[EvaluationMetrics]] = {
            "MAHLV": [],
            "B1_TopoGuard": [],
            "B2_SecureBinder": [],
            "B3_Gao_Xu": [],
            "B4_RandomForest": [],
        }
        for seed in seeds:
            train_raw = generate_scenario_trace(spec4, num_benign=80, attacks_per_type=20, seed=seed + 500)
            test_raw = generate_scenario_trace(spec4, num_benign=150, attacks_per_type=30, seed=seed)
            if use_impairments:
                train_trace, _ = _apply_shared_mobile_impairments(train_raw, seed=seed + 500)
                test_trace, delayed_idx = _apply_shared_mobile_impairments(test_raw, seed=seed)
            else:
                train_trace, test_trace, delayed_idx = train_raw, test_raw, set()

            buckets["MAHLV"].append(_eval_mahlv(test_trace, cfg4, delayed_benign_indices=delayed_idx))
            buckets["B1_TopoGuard"].append(TopoGuardBaseline().evaluate_trace(test_trace, cfg4))
            buckets["B2_SecureBinder"].append(SecureBinderBaseline().evaluate_trace(test_trace, cfg4))
            buckets["B3_Gao_Xu"].append(GaoXuBaseline().evaluate_trace(test_trace, cfg4))
            rf = RandomForestBaseline(n_trees=15, seed=seed)
            rf.fit(train_trace, cfg4)
            buckets["B4_RandomForest"].append(rf.evaluate_trace(test_trace, cfg4))

        for name, runs in buckets.items():
            rows.append(_aggregate_metrics(mode_name, name, runs))

    # E2: MAHLV per-attacker (A1-A4) under shared-interface mobility (100 benign + 40 attacks/run)
    for atk in (
        ScenarioKind.A1_NAIVE,
        ScenarioKind.A2_TIMING_AWARE,
        ScenarioKind.A3_NEIGHBOUR_RSU,
        ScenarioKind.A4_VICTIM_SUPPRESSION,
    ):
        runs: list[EvaluationMetrics] = []
        for seed in seeds:
            raw = generate_scenario_trace(spec4, num_benign=100, attacks_per_type=40, seed=seed)
            imp, delayed_idx = _apply_shared_mobile_impairments(raw, seed=seed)
            sub_idx = {i for i, s in enumerate(imp) if s.kind in (ScenarioKind.BENIGN, atk)}
            filtered: list[TraceStep] = []
            filtered_delayed: set[int] = set()
            for i in sorted(sub_idx):
                if i in delayed_idx:
                    filtered_delayed.add(len(filtered))
                filtered.append(imp[i])
            runs.append(_eval_mahlv(filtered, cfg4, delayed_benign_indices=filtered_delayed))
        rows.append(_aggregate_metrics("E2_PER_ATTACK", atk.value, runs))

    # E3: Single-signal ablation under hard shared-interface mobility (270 claims/run)
    ablation_weights: dict[str, WeightsConfig] = {
        "full_mahlv": WeightsConfig(0.20, 0.20, 0.20, 0.20, 0.20),
        "ablate_no_r1": WeightsConfig(0.00, 0.25, 0.25, 0.25, 0.25),
        "ablate_no_r2": WeightsConfig(0.25, 0.00, 0.25, 0.25, 0.25),
        "ablate_no_r3": WeightsConfig(0.25, 0.25, 0.00, 0.25, 0.25),
        "ablate_no_r4": WeightsConfig(0.25, 0.25, 0.25, 0.00, 0.25),
        "ablate_no_r5": WeightsConfig(0.25, 0.25, 0.25, 0.25, 0.00),
    }
    for label, w in ablation_weights.items():
        cfg_ab = MAHLVConfig(
            weights=w,
            kinematics=cfg4.kinematics,
            windows=cfg4.windows,
            thresholds=cfg4.thresholds,
            logging=cfg4.logging,
            rsu_coordinates=cfg4.rsu_coordinates,
        )
        runs = []
        for seed in seeds:
            raw = generate_scenario_trace(spec4, num_benign=150, attacks_per_type=30, seed=seed)
            imp, delayed_idx = _apply_shared_mobile_impairments(raw, seed=seed)
            runs.append(_eval_mahlv(imp, cfg_ab, delayed_benign_indices=delayed_idx))
        rows.append(_aggregate_metrics("E3_ABLATION", label, runs))

    # E4: Scalability (4/7/10 RSUs, 50/100/200 stations) with larger workloads
    for num_rsus, num_stations, n_benign, n_atk in (
        (4, 50, 100, 15),
        (7, 100, 200, 20),
        (10, 200, 400, 30),
    ):
        spec_s = generate_highway_topology(num_rsus=num_rsus, num_stations=num_stations)
        base_s = topology_to_mahlv_config(spec_s)
        cfg_s = MAHLVConfig(
            weights=base_s.weights,
            kinematics=base_s.kinematics,
            windows=base_s.windows,
            thresholds=cfg4.thresholds,
            logging=base_s.logging,
            rsu_coordinates=base_s.rsu_coordinates,
        )
        runs = []
        for seed in seeds:
            raw = generate_scenario_trace(spec_s, num_benign=n_benign, attacks_per_type=n_atk, seed=seed)
            imp, delayed_idx = _apply_shared_mobile_impairments(raw, seed=seed)
            runs.append(_eval_mahlv(imp, cfg_s, measure_memory=True, delayed_benign_indices=delayed_idx))
        rows.append(_aggregate_metrics("E4_SCALABILITY", f"{num_rsus}RSU_{num_stations}STA", runs))

    # E5: Repeat E2 on second controller (MAHLVPoxCore) under identical shared-mobile impairments (140 claims/run)
    for atk in (
        ScenarioKind.A1_NAIVE,
        ScenarioKind.A2_TIMING_AWARE,
        ScenarioKind.A3_NEIGHBOUR_RSU,
        ScenarioKind.A4_VICTIM_SUPPRESSION,
    ):
        runs = []
        for seed in seeds:
            raw = generate_scenario_trace(spec4, num_benign=100, attacks_per_type=40, seed=seed)
            imp, delayed_idx = _apply_shared_mobile_impairments(raw, seed=seed)
            sub_idx = {i for i, s in enumerate(imp) if s.kind in (ScenarioKind.BENIGN, atk)}
            filtered: list[TraceStep] = []
            filtered_delayed: set[int] = set()
            for i in sorted(sub_idx):
                if i in delayed_idx:
                    filtered_delayed.add(len(filtered))
                filtered.append(imp[i])
            runs.append(_eval_pox_controller(filtered, cfg4_fast, delayed_benign_indices=filtered_delayed))
        rows.append(_aggregate_metrics("E5_POX_CONTROLLER", atk.value, runs))

    # E6: Parameter sensitivity: (k, N) with k up to 5.0 so adaptive threshold activates above tau_floor=0.35
    for k_val, n_val in ((1.5, 50), (2.0, 100), (5.0, 100)):
        cfg_p = MAHLVConfig(
            weights=cfg4.weights,
            kinematics=cfg4.kinematics,
            windows=cfg4.windows,
            thresholds=ThresholdsConfig(N=n_val, N_0=20, k=k_val, tau_floor=0.35, lambda_ratio=0.5),
            logging=cfg4.logging,
            rsu_coordinates=cfg4.rsu_coordinates,
        )
        runs = []
        for seed in seeds:
            raw = generate_scenario_trace(spec4, num_benign=150, attacks_per_type=30, seed=seed)
            imp, delayed_idx = _apply_shared_mobile_impairments(raw, seed=seed)
            runs.append(_eval_mahlv(imp, cfg_p, delayed_benign_indices=delayed_idx))
        rows.append(_aggregate_metrics("E6_SENSITIVITY", f"k={k_val}_N={n_val}", runs))

    weight_configs: dict[str, WeightsConfig] = {
        "w_kinematic_heavy": WeightsConfig(0.15, 0.15, 0.30, 0.20, 0.20),
        "w_assoc_bind_heavy": WeightsConfig(0.28, 0.14, 0.20, 0.14, 0.24),
        "w_probe_flow_heavy": WeightsConfig(0.15, 0.28, 0.15, 0.27, 0.15),
    }
    for w_label, w_cfg in weight_configs.items():
        cfg_w = MAHLVConfig(
            weights=w_cfg,
            kinematics=cfg4.kinematics,
            windows=cfg4.windows,
            thresholds=cfg4.thresholds,
            logging=cfg4.logging,
            rsu_coordinates=cfg4.rsu_coordinates,
        )
        runs = []
        for seed in seeds:
            raw = generate_scenario_trace(spec4, num_benign=150, attacks_per_type=30, seed=seed)
            imp, delayed_idx = _apply_shared_mobile_impairments(raw, seed=seed)
            runs.append(_eval_mahlv(imp, cfg_w, delayed_benign_indices=delayed_idx))
        rows.append(_aggregate_metrics("E6_SENSITIVITY", w_label, runs))

    for dr, da in ((0.1, 2.0), (0.5, 2.0), (1.0, 2.0), (0.5, 0.2), (0.5, 5.0)):
        cfg_t = MAHLVConfig(
            weights=cfg4.weights,
            kinematics=cfg4.kinematics,
            windows=cfg4.windows.__class__(
                T_p=cfg4.windows.T_p,
                delta_a=da,
                delta_f=cfg4.windows.delta_f,
                delta_d=cfg4.windows.delta_d,
                delta_r=dr,
                n_min=cfg4.windows.n_min,
            ),
            thresholds=cfg4.thresholds,
            logging=cfg4.logging,
            rsu_coordinates=cfg4.rsu_coordinates,
        )
        runs = []
        for seed in seeds:
            raw = generate_scenario_trace(spec4, num_benign=150, attacks_per_type=30, seed=seed)
            imp, delayed_idx = _apply_shared_mobile_impairments(raw, seed=seed)
            runs.append(_eval_mahlv(imp, cfg_t, delayed_benign_indices=delayed_idx))
        rows.append(_aggregate_metrics("E6_SENSITIVITY", f"dr={dr}_da={da}", runs))

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        dict_rows = [asdict(r) for r in rows]
        (out / "section8_10seed_results.json").write_text(json.dumps(dict_rows, indent=2), encoding="utf-8")
        fieldnames = list(AggregatedExperimentRow.__dataclass_fields__.keys())
        with (out / "section8_10seed_results.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(dict_rows)

    return rows


def run_roc_pr_sweep(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    thresholds: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90),
    output_dir: str | Path | None = None,
) -> list[ROCPRPoint]:
    """Sweep score threshold across 10 seeds to produce ROC and Precision-Recall curve data."""
    spec = generate_highway_topology(num_rsus=4, num_stations=50)
    cfg = topology_to_mahlv_config(spec)
    # Collect initial fused scores S for all claims across seeds
    per_seed_scores: list[list[tuple[float, bool]]] = []
    for seed in seeds:
        raw = generate_scenario_trace(spec, num_benign=150, attacks_per_type=30, seed=seed)
        imp, _ = _apply_shared_mobile_impairments(raw, seed=seed)
        arp = StubARPProbeProvider()
        flow = StubFlowStatsProvider()
        engine = MAHLVEngine(cfg, arp_provider=arp, flow_provider=flow)
        scored: list[tuple[float, bool]] = []
        for step in imp:
            mac = step.initial_event.mac
            engine.process_event(step.initial_event)
            engine.record_association(mac, step.initial_event.rsu_id, step.initial_event.timestamp)
            if step.disassoc_time is not None:
                engine.record_disassociation(mac, step.initial_event.rsu_id, step.disassoc_time)
            arp.set_reply(mac, step.arp_reply_at_old)
            flow.set_packet_delta(mac, step.old_port_packet_delta)
            res = engine.process_event(step.claim_event)
            if res.score is not None:
                scored.append((res.score, step.kind != ScenarioKind.BENIGN))
        per_seed_scores.append(scored)

    points: list[ROCPRPoint] = []
    for th in thresholds:
        tprs, fprs, precs, f1s = [], [], [], []
        for scored in per_seed_scores:
            tp = sum(1 for s, atk in scored if atk and s >= th)
            fn = sum(1 for s, atk in scored if atk and s < th)
            fp = sum(1 for s, atk in scored if not atk and s >= th)
            tn = sum(1 for s, atk in scored if not atk and s < th)
            tpr = tp / (tp + fn) if (tp + fn) else 0.0
            fpr = fp / (fp + tn) if (fp + tn) else 0.0
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            f1 = (2 * prec * tpr / (prec + tpr)) if (prec + tpr) else 0.0
            tprs.append(tpr)
            fprs.append(fpr)
            precs.append(prec)
            f1s.append(f1)
        points.append(
            ROCPRPoint(
                threshold=th,
                tpr_mean=round(sum(tprs) / len(tprs), 4),
                fpr_mean=round(sum(fprs) / len(fprs), 4),
                precision_mean=round(sum(precs) / len(precs), 4),
                f1_mean=round(sum(f1s) / len(f1s), 4),
            )
        )

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        dict_pts = [asdict(p) for p in points]
        (out / "section8_roc_pr_curve.json").write_text(json.dumps(dict_pts, indent=2), encoding="utf-8")
        fieldnames = list(ROCPRPoint.__dataclass_fields__.keys())
        with (out / "section8_roc_pr_curve.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(dict_pts)

    return points


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run MAHLV Phase 4 Experiments")
    parser.add_argument("--output-dir", type=str, default="logs/eval", help="Directory for CSV/JSON output")
    parser.add_argument("--protocol", choices=("legacy", "section8"), default="section8")
    parser.add_argument("--seed", type=int, default=42, help="Single seed for legacy mode")
    parser.add_argument("--seed-start", type=int, default=200, help="Starting seed for 10-seed Section VIII")
    args = parser.parse_args(argv)

    if args.protocol == "legacy":
        rows = run_all_experiments(output_dir=args.output_dir, seed=args.seed)
        print(f"{'Experiment':<20} {'Variant':<22} {'DR':>6} {'FPR':>6} {'Lat(ms)':>8}")
        print("-" * 68)
        for r in rows:
            print(
                f"{r.experiment:<20} {r.variant:<22} "
                f"{r.detection_rate:>6.2%} {r.false_positive_rate:>6.2%} {r.mean_latency_ms:>8.4f}"
            )
        return 0

    seeds = tuple(range(args.seed_start, args.seed_start + 10))
    agg_rows = run_section8_protocol(seeds=seeds, output_dir=args.output_dir)
    roc_pts = run_roc_pr_sweep(seeds=seeds, output_dir=args.output_dir)
    print(
        f"{'Experiment':<18} {'Variant':<18} {'TPR ± CI95':<15} "
        f"{'FPR ± CI95':<15} {'F1':>5} {'p99(ms)':>7} {'Rec':>5} {'Prb':>5} {'CPU(ms)':>7} {'Mem(KB)':>7}"
    )
    print("-" * 108)
    for r in agg_rows:
        tpr_str = f"{r.tpr_mean:.2%}±{r.tpr_ci95:.2%}"
        fpr_str = f"{r.fpr_mean:.2%}±{r.fpr_ci95:.2%}"
        print(
            f"{r.experiment:<18} {r.variant:<18} {tpr_str:<15} "
            f"{fpr_str:<15} {r.f1_mean:>5.3f} {r.p99_latency_ms:>7.4f} "
            f"{r.recheck_mean:>5.1f} {r.probes_per_claim_mean:>5.2f} {r.cpu_time_ms:>7.2f} {r.peak_memory_kb:>7.1f}"
        )
    print(f"\nExported {len(agg_rows)} 10-seed rows + {len(roc_pts)} ROC/PR points to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
