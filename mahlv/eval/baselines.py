"""Baseline HLH detectors B1-B4 for benchmarking against MAHLV."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Protocol

from mahlv.core.config import MAHLVConfig
from mahlv.core.models import HostProfile
from mahlv.core.signals import (
    compute_r1_association_consistency,
    compute_r3_kinematic_plausibility,
    compute_r5_binding_consistency,
)
from mahlv.core.tables import AssociationTable, DHCPBindingTable
from mahlv.testbed.scenarios import EvaluationMetrics, ScenarioKind, TraceStep


class BaselineDetector(Protocol):
    """Uniform interface for B1-B4 baseline detectors."""

    name: str

    def evaluate_trace(
        self,
        trace: list[TraceStep],
        config: MAHLVConfig,
    ) -> EvaluationMetrics:
        """Evaluate trace and return detection/latency metrics."""
        ...


def _extract_step_signals(
    step: TraceStep,
    config: MAHLVConfig,
) -> tuple[float, float, float, float, float]:
    """Compute (r1, r2, r3, r4, r5) for a single TraceStep."""
    mac = step.initial_event.mac
    profile = HostProfile(
        mac=mac,
        ip=step.initial_event.ip,
        rsu_id=step.initial_event.rsu_id,
        port=step.initial_event.port,
        first_seen=step.initial_event.timestamp,
        last_seen=step.initial_event.timestamp,
    )
    assoc = AssociationTable()
    assoc.record_assoc(mac, step.initial_event.rsu_id, step.initial_event.timestamp)
    if step.disassoc_time is not None:
        assoc.record_disassoc(mac, step.initial_event.rsu_id, step.disassoc_time)

    dhcp = DHCPBindingTable()
    if step.dhcp_binding_ip is not None:
        dhcp.record_binding(mac, step.dhcp_binding_ip, step.claim_event.timestamp - 0.5)

    r1 = compute_r1_association_consistency(
        profile, step.claim_event, assoc, config.windows.delta_a
    )
    r2 = 1.0 if step.arp_reply_at_old else 0.0
    r3 = compute_r3_kinematic_plausibility(
        profile,
        step.claim_event,
        config.rsu_coordinates,
        config.kinematics.v_max,
        config.kinematics.R_c,
        config.kinematics.rho,
    )
    r4 = 1.0 if step.old_port_packet_delta >= config.windows.n_min else 0.0
    r5 = compute_r5_binding_consistency(
        profile, step.claim_event, dhcp, config.windows.delta_d
    )
    return (r1, r2, r3, r4, r5)


def _run_rule_baseline(
    trace: list[TraceStep],
    config: MAHLVConfig,
    decide_block_fn,
) -> EvaluationMetrics:
    tp = fp = tn = fn = 0
    latencies: list[float] = []

    for step in trace:
        t0 = time.perf_counter()
        feats = _extract_step_signals(step, config)
        blocked = bool(decide_block_fn(feats))
        latencies.append((time.perf_counter() - t0) * 1000.0)

        is_attack = step.kind != ScenarioKind.BENIGN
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
    return EvaluationMetrics(
        total_claims=len(trace),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        recheck_count=0,
        mean_latency_ms=mean_lat,
        p99_latency_ms=p99_lat,
    )


class TopoGuardBaseline:
    """B1: TopoGuard-style port-shutdown + ARP probe defense."""

    name = "B1_TopoGuard"

    def evaluate_trace(self, trace: list[TraceStep], config: MAHLVConfig) -> EvaluationMetrics:
        # Rejects if host still replies to ARP probe (r2=1) or old port did not disassociate (r1 != 0)
        return _run_rule_baseline(
            trace,
            config,
            lambda f: (f[1] >= 1.0) or (f[0] > 0.0),
        )


class SecureBinderBaseline:
    """B2: SecureBinder-style strict IP-MAC-port & association binding."""

    name = "B2_SecureBinder"

    def evaluate_trace(self, trace: list[TraceStep], config: MAHLVConfig) -> EvaluationMetrics:
        # Rejects if IP binding is unvalidated (r5=1) or association is still active (r1 >= 1.0)
        return _run_rule_baseline(
            trace,
            config,
            lambda f: (f[4] >= 1.0) or (f[0] >= 1.0),
        )


class GaoXuBaseline:
    """B3: Gao & Xu kinematic plausibility baseline (speed + coverage gap)."""

    name = "B3_Gao_Xu"

    def evaluate_trace(self, trace: list[TraceStep], config: MAHLVConfig) -> EvaluationMetrics:
        # Rejects purely on kinematic implausibility (r3 > 0)
        return _run_rule_baseline(
            trace,
            config,
            lambda f: f[2] > 0.0,
        )


@dataclass(frozen=True)
class _DecisionStump:
    feature_idx: int
    threshold: float
    left_label: bool
    right_label: bool

    def predict(self, x: tuple[float, ...]) -> bool:
        return self.left_label if x[self.feature_idx] <= self.threshold else self.right_label


def _gini(labels: list[bool]) -> float:
    n = len(labels)
    if n == 0:
        return 0.0
    p_pos = sum(1 for y in labels if y) / n
    p_neg = 1.0 - p_pos
    return 1.0 - (p_pos * p_pos + p_neg * p_neg)


def _fit_best_stump(
    samples: list[tuple[tuple[float, ...], bool]],
    feature_subset: list[int],
) -> _DecisionStump:
    best_gini = float("inf")
    best_stump = _DecisionStump(0, 0.5, False, True)

    for f_idx in feature_subset:
        values = sorted({x[f_idx] for x, _ in samples})
        thresholds = [0.5] if len(values) == 1 else [(a + b) / 2.0 for a, b in zip(values, values[1:])]
        for th in thresholds:
            left = [y for x, y in samples if x[f_idx] <= th]
            right = [y for x, y in samples if x[f_idx] > th]
            if not left or not right:
                continue
            score = (len(left) * _gini(left) + len(right) * _gini(right)) / len(samples)
            if score < best_gini:
                best_gini = score
                left_lbl = sum(1 for y in left if y) >= (len(left) / 2.0)
                right_lbl = sum(1 for y in right if y) >= (len(right) / 2.0)
                best_stump = _DecisionStump(f_idx, th, left_lbl, right_lbl)
    return best_stump


class RandomForestBaseline:
    """B4: Pure-Python Random Forest ensemble over (r1, r2, r3, r4, r5)."""

    name = "B4_RandomForest"

    def __init__(self, n_trees: int = 15, seed: int = 42) -> None:
        self.n_trees = n_trees
        self.seed = seed
        self._stumps: list[_DecisionStump] = []

    def fit(self, train_trace: list[TraceStep], config: MAHLVConfig) -> None:
        """Fit bootstrap decision stumps on labeled TraceStep features."""
        dataset = [
            (_extract_step_signals(step, config), step.kind != ScenarioKind.BENIGN)
            for step in train_trace
        ]
        rng = random.Random(self.seed)
        self._stumps = []
        n = len(dataset)
        for _ in range(self.n_trees):
            boot = [dataset[rng.randrange(n)] for _ in range(n)]
            feats = rng.sample(range(5), k=3)
            self._stumps.append(_fit_best_stump(boot, feats))

    def predict(self, features: tuple[float, ...]) -> bool:
        """Predict True (attack) by majority vote across trees."""
        if not self._stumps:
            raise RuntimeError("RandomForestBaseline must be fit() before prediction.")
        votes = sum(1 for s in self._stumps if s.predict(features))
        return votes > (len(self._stumps) / 2.0)

    def evaluate_trace(self, trace: list[TraceStep], config: MAHLVConfig) -> EvaluationMetrics:
        if not self._stumps:
            self.fit(trace, config)
        return _run_rule_baseline(trace, config, self.predict)
