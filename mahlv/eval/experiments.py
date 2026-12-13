"""Experiments E1-E6 and weight/signal ablation runner for MAHLV (Phase 4)."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from mahlv.core.config import MAHLVConfig, WeightsConfig
from mahlv.core.engine import MAHLVEngine
from mahlv.core.models import DecisionType
from mahlv.core.signals import StubARPProbeProvider, StubFlowStatsProvider
from mahlv.eval.baselines import (
    GaoXuBaseline,
    RandomForestBaseline,
    SecureBinderBaseline,
    TopoGuardBaseline,
)
from mahlv.testbed.scenarios import (
    EvaluationMetrics,
    ScenarioKind,
    TraceStep,
    evaluate_trace_on_engine,
    generate_scenario_trace,
)
from mahlv.testbed.topology import generate_highway_topology, topology_to_mahlv_config


@dataclass(frozen=True)
class ExperimentRow:
    """Single result row for E1-E6 and ablation tables."""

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


def _eval_mahlv(trace: list[TraceStep], cfg: MAHLVConfig) -> EvaluationMetrics:
    arp = StubARPProbeProvider()
    flow = StubFlowStatsProvider()
    engine = MAHLVEngine(cfg, arp_provider=arp, flow_provider=flow)
    return evaluate_trace_on_engine(engine, arp, flow, trace)


def run_e1_baseline_comparison(seed: int = 42) -> list[ExperimentRow]:
    """E1: Compare MAHLV vs B1-B4 on mixed benign + A1-A4 trace."""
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


def run_e2_per_attack_breakdown(seed: int = 42) -> list[ExperimentRow]:
    """E2: Evaluate MAHLV individually on A1, A2, A3, and A4."""
    spec = generate_highway_topology(num_rsus=4, num_stations=50)
    cfg = topology_to_mahlv_config(spec)
    full_trace = generate_scenario_trace(spec, num_benign=20, attacks_per_type=10, seed=seed)

    benign_steps = [s for s in full_trace if s.kind == ScenarioKind.BENIGN]
    rows: list[ExperimentRow] = []
    for atk_kind in (
        ScenarioKind.A1_NAIVE,
        ScenarioKind.A2_TIMING_AWARE,
        ScenarioKind.A3_NEIGHBOUR_RSU,
        ScenarioKind.A4_VICTIM_SUPPRESSION,
    ):
        subset = benign_steps + [s for s in full_trace if s.kind == atk_kind]
        rows.append(_to_row("E2_PER_ATTACK", atk_kind.value, _eval_mahlv(subset, cfg)))
    return rows


def run_e3_scalability(seed: int = 42) -> list[ExperimentRow]:
    """E3: Scale MAHLV across (4 RSUs, 50 STAs), (7, 100), and (10, 200)."""
    rows: list[ExperimentRow] = []
    for num_rsus, num_stations in ((4, 50), (7, 100), (10, 200)):
        spec = generate_highway_topology(num_rsus=num_rsus, num_stations=num_stations)
        cfg = topology_to_mahlv_config(spec)
        trace = generate_scenario_trace(spec, num_benign=num_stations, attacks_per_type=10, seed=seed)
        rows.append(
            _to_row("E3_SCALABILITY", f"{num_rsus}RSU_{num_stations}STA", _eval_mahlv(trace, cfg))
        )
    return rows


def run_e4_delayed_disassoc(seed: int = 42) -> list[ExperimentRow]:
    """E4: Delayed disassociation on benign handoffs (MAHLV RECHECK vs B1 TopoGuard)."""
    spec = generate_highway_topology(num_rsus=4, num_stations=50)
    cfg = topology_to_mahlv_config(spec)
    base_trace = generate_scenario_trace(spec, num_benign=20, attacks_per_type=5, seed=seed)

    # Simulate benign handoffs where disassociation arrives 0.2s after claim (within delta_r=0.5s)
    delayed_trace: list[TraceStep] = []
    for step in base_trace:
        if step.kind == ScenarioKind.BENIGN:
            delayed_trace.append(
                TraceStep(
                    kind=step.kind,
                    initial_event=step.initial_event,
                    claim_event=step.claim_event,
                    disassoc_time=None,  # Not yet arrived at initial claim time
                    arp_reply_at_old=False,
                    old_port_packet_delta=0,
                )
            )
        else:
            delayed_trace.append(step)

    # Evaluate MAHLV with late disassociation arriving before recheck due_at
    arp = StubARPProbeProvider()
    flow = StubFlowStatsProvider()
    engine = MAHLVEngine(cfg, arp_provider=arp, flow_provider=flow)
    tp = fp = tn = fn = 0
    latencies: list[float] = []
    for step in delayed_trace:
        mac = step.initial_event.mac
        engine.process_event(step.initial_event)
        engine.record_association(mac, step.initial_event.rsu_id, step.initial_event.timestamp)
        arp.set_reply(mac, step.arp_reply_at_old)
        flow.set_packet_delta(mac, step.old_port_packet_delta)

        res = engine.process_event(step.claim_event)
        latencies.append(res.latency_ms)
        decision = res.decision
        if decision == DecisionType.RECHECK:
            if step.kind == ScenarioKind.BENIGN:
                # Delayed disassoc arrives during delta_r
                engine.record_disassociation(
                    mac, step.initial_event.rsu_id, step.claim_event.timestamp + 0.2
                )
            rec = engine.process_recheck(mac, step.claim_event.timestamp + cfg.windows.delta_r)
            if rec is not None:
                decision = rec.decision

        is_atk = step.kind != ScenarioKind.BENIGN
        blocked = decision in (DecisionType.REJECT, DecisionType.REJECT_SHORT)
        if is_atk and blocked:
            tp += 1
        elif is_atk:
            fn += 1
        elif blocked:
            fp += 1
        else:
            tn += 1

    mahlv_metrics = EvaluationMetrics(
        total_claims=len(delayed_trace),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        recheck_count=0,
        mean_latency_ms=sum(latencies) / len(latencies),
    )
    b1_metrics = TopoGuardBaseline().evaluate_trace(delayed_trace, cfg)
    return [
        _to_row("E4_DELAYED_DISASSOC", "MAHLV", mahlv_metrics),
        _to_row("E4_DELAYED_DISASSOC", "B1_TopoGuard", b1_metrics),
    ]


def run_e5_latency_benchmark(seed: int = 42) -> list[ExperimentRow]:
    """E5: Per-claim verification latency benchmark (NFR1 < 10 ms)."""
    spec = generate_highway_topology(num_rsus=10, num_stations=200)
    cfg = topology_to_mahlv_config(spec)
    trace = generate_scenario_trace(spec, num_benign=150, attacks_per_type=15, seed=seed)
    return [_to_row("E5_LATENCY", "MAHLV_210_claims", _eval_mahlv(trace, cfg))]


def run_e6_weight_ablation(seed: int = 42) -> list[ExperimentRow]:
    """E6: Weight sensitivity and single-signal ablation study."""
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
    """Run E1-E6 and optionally export CSV and JSON reports."""
    rows: list[ExperimentRow] = []
    rows.extend(run_e1_baseline_comparison(seed=seed))
    rows.extend(run_e2_per_attack_breakdown(seed=seed))
    rows.extend(run_e3_scalability(seed=seed))
    rows.extend(run_e4_delayed_disassoc(seed=seed))
    rows.extend(run_e5_latency_benchmark(seed=seed))
    rows.extend(run_e6_weight_ablation(seed=seed))

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / "experiments_summary.json"
        csv_path = out / "experiments_summary.csv"

        dict_rows = [asdict(r) for r in rows]
        json_path.write_text(json.dumps(dict_rows, indent=2), encoding="utf-8")

        fieldnames = list(ExperimentRow.__dataclass_fields__.keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(dict_rows)

    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run MAHLV Phase 4 Experiments E1-E6")
    parser.add_argument("--output-dir", type=str, default="logs/eval", help="Directory for CSV/JSON output")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(argv)

    rows = run_all_experiments(output_dir=args.output_dir, seed=args.seed)
    print(f"{'Experiment':<20} {'Variant':<22} {'DR':>6} {'FPR':>6} {'Lat(ms)':>8}")
    print("-" * 68)
    for r in rows:
        print(
            f"{r.experiment:<20} {r.variant:<22} "
            f"{r.detection_rate:>6.2%} {r.false_positive_rate:>6.2%} {r.mean_latency_ms:>8.4f}"
        )
    print(f"\nExported {len(rows)} rows to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
