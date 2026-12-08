"""CLI simulation runner demonstrating MAHLV Milestone 1 worked scenarios."""

from __future__ import annotations

import argparse
from pathlib import Path

from mahlv.core.config import load_config
from mahlv.core.engine import MAHLVEngine
from mahlv.core.logger import DecisionLogger
from mahlv.core.models import HostEvent, VerificationResult
from mahlv.core.signals import StubARPProbeProvider, StubFlowStatsProvider

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "mahlv_default.yaml"


def _format_result(label: str, res: VerificationResult) -> str:
    if res.signals is None:
        return (
            f"[{label}] claim={res.claim_type.value:<15} "
            f"decision=N/A           latency={res.latency_ms:.3f} ms"
        )
    s = res.signals
    return (
        f"[{label}] claim={res.claim_type.value:<15} "
        f"r=({s.r1:.1f},{s.r2:.1f},{s.r3:.2f},{s.r4:.1f},{s.r5:.1f}) "
        f"S={res.score:.3f} tau=({res.tau_low:.3f},{res.tau_high:.3f}) "
        f"decision={res.decision.value:<12} latency={res.latency_ms:.3f} ms"
    )


def run_demo(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    log_path: str | Path | None = "logs/demo_decisions.jsonl",
) -> list[tuple[str, VerificationResult]]:
    """Run worked scenarios (Legitimate Handoff, Delayed Disassoc RECHECK, Hijack REJECT)."""
    cfg = load_config(config_path)
    arp = StubARPProbeProvider()
    flow = StubFlowStatsProvider()
    logger = DecisionLogger(log_path)
    engine = MAHLVEngine(cfg, arp_provider=arp, flow_provider=flow, decision_logger=logger)

    outputs: list[tuple[str, VerificationResult]] = []

    # Scenario 1: Legitimate vehicular handoff (rsu1 -> rsu2 in 10s, clean disassoc)
    mac1 = "00:11:22:33:44:01"
    outputs.append(("S1:reg", engine.process_event(HostEvent(mac1, "10.0.0.1", "rsu1", 1, 100.0))))
    engine.record_association(mac1, "rsu1", 100.0)
    outputs.append(("S1:ref", engine.process_event(HostEvent(mac1, "10.0.0.1", "rsu1", 1, 105.0))))
    engine.record_disassociation(mac1, "rsu1", 114.0)
    outputs.append(("S1:mig", engine.process_event(HostEvent(mac1, "10.0.0.1", "rsu2", 2, 115.0))))

    # Scenario 2: Delayed disassociation -> RECHECK -> ACCEPT
    mac2 = "00:11:22:33:44:02"
    outputs.append(("S2:reg", engine.process_event(HostEvent(mac2, "10.0.0.2", "rsu1", 1, 200.0))))
    engine.record_association(mac2, "rsu1", 200.0)
    outputs.append(("S2:mig", engine.process_event(HostEvent(mac2, "10.0.0.2", "rsu2", 1, 210.0))))
    engine.record_disassociation(mac2, "rsu1", 210.2)
    for res in engine.process_due_rechecks(210.5):
        outputs.append(("S2:rec", res))

    # Scenario 3: Host Location Hijacking Attack -> REJECT
    mac3 = "00:11:22:33:44:03"
    outputs.append(("S3:reg", engine.process_event(HostEvent(mac3, "10.0.0.3", "rsu1", 1, 300.0))))
    engine.record_association(mac3, "rsu1", 300.0)
    arp.set_reply(mac3, True)
    flow.set_packet_delta(mac3, 12)
    outputs.append(("S3:atk", engine.process_event(HostEvent(mac3, "10.0.0.99", "rsu3", 3, 300.5))))

    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MAHLV Milestone 1 CLI Simulation Demo")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to YAML/JSON config")
    parser.add_argument("--log-path", type=str, default="logs/demo_decisions.jsonl", help="JSONL decision log path")
    args = parser.parse_args(argv)

    print("=== MAHLV Milestone 1 Verification Demo ===")
    results = run_demo(config_path=args.config, log_path=args.log_path)
    for label, res in results:
        print(_format_result(label, res))
    print(f"Decision log written to: {args.log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
