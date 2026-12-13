"""Lightweight HTTP server wiring the interactive frontend simulation to MAHLV backend."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from mahlv.core.config import MAHLVConfig, WeightsConfig, load_config
from mahlv.core.engine import MAHLVEngine
from mahlv.core.models import DecisionType, HostEvent
from mahlv.core.signals import StubARPProbeProvider, StubFlowStatsProvider
from mahlv.eval.experiments import (
    run_e1_baseline_comparison,
    run_e4_delayed_disassoc,
    run_e6_weight_ablation,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "mahlv_default.yaml"


def simulate_scenario(scenario: str, base_cfg: MAHLVConfig) -> dict[str, Any]:
    """Run a named scenario through the real MAHLVEngine and return step-by-step trace."""
    arp = StubARPProbeProvider()
    flow = StubFlowStatsProvider()
    engine = MAHLVEngine(base_cfg, arp_provider=arp, flow_provider=flow)

    mac = "02:00:00:00:00:01"
    ip = "10.0.0.1"
    timeline: list[dict[str, Any]] = []

    def push_step(
        step_title: str,
        detail: str,
        car_x: float,
        car_rsu: str,
        sim_time_s: float,
        attacker_x: float | None = None,
        attacker_rsu: str | None = None,
        packet_type: str = "INFO",
        res=None,
    ) -> None:
        entry: dict[str, Any] = {
            "title": step_title,
            "detail": detail,
            "car_x": car_x,
            "car_rsu": car_rsu,
            "sim_time_s": round(sim_time_s, 2),
            "attacker_x": attacker_x,
            "attacker_rsu": attacker_rsu,
            "packet_type": packet_type,
        }
        if res is not None:
            entry["claim_type"] = res.claim_type.value
            entry["decision"] = res.decision.value if res.decision else None
            entry["score"] = round(res.score, 4) if res.score is not None else None
            entry["tau_low"] = round(res.tau_low, 4) if res.tau_low is not None else None
            entry["tau_high"] = round(res.tau_high, 4) if res.tau_high is not None else None
            entry["latency_ms"] = round(res.latency_ms, 4)
            if res.signals is not None:
                entry["signals"] = {
                    "r1": round(res.signals.r1, 4),
                    "r2": round(res.signals.r2, 4),
                    "r3": round(res.signals.r3, 4),
                    "r4": round(res.signals.r4, 4),
                    "r5": round(res.signals.r5, 4),
                }
        timeline.append(entry)

    # Initial registration at rsu1 (x=0)
    r_reg = engine.process_event(HostEvent(mac, ip, "rsu1", 1, 100.0))
    engine.record_association(mac, "rsu1", 100.0)
    push_step(
        "1. Vehicle Enters Highway",
        "Car X registers at rsu1 (0m). ClaimDetector classifies as NEW_HOST.",
        car_x=0.0,
        car_rsu="rsu1",
        sim_time_s=0.0,
        packet_type="NEW_HOST",
        res=r_reg,
    )

    if scenario == "benign":
        r_ref = engine.process_event(HostEvent(mac, ip, "rsu1", 1, 101.0))
        push_step(
            "2. Normal Traffic Refresh",
            "Car X drives at 12.5 m/s (45 km/h) under rsu1 coverage (12.5m) -> REFRESH.",
            car_x=12.5,
            car_rsu="rsu1",
            sim_time_s=1.0,
            packet_type="REFRESH",
            res=r_ref,
        )
        engine.record_disassociation(mac, "rsu1", 110.0)
        push_step(
            "3. Midway Disassociation (125m)",
            "At the 125m midpoint (overlap zone 100m–150m), rsu1 cleanly disassociates Car X.",
            car_x=125.0,
            car_rsu="rsu1",
            sim_time_s=10.0,
            packet_type="DISASSOC",
        )
        r_mig = engine.process_event(HostEvent(mac, ip, "rsu2", 1, 110.2))
        push_step(
            "4. Midway Handoff to RSU2 (127.5m)",
            "Just past midpoint, Car X associates with rsu2 (dt=9.2s -> 27.2 m/s <= 30 m/s) -> ACCEPT.",
            car_x=127.5,
            car_rsu="rsu2",
            sim_time_s=10.2,
            packet_type="ACCEPT",
            res=r_mig,
        )
        r_ref2 = engine.process_event(HostEvent(mac, ip, "rsu2", 1, 120.0))
        push_step(
            "5. Driving Under RSU2",
            "Car X continues smoothly under rsu2 coverage to 250m -> REFRESH.",
            car_x=250.0,
            car_rsu="rsu2",
            sim_time_s=20.0,
            packet_type="REFRESH",
            res=r_ref2,
        )

    elif scenario == "delayed":
        r_mig = engine.process_event(HostEvent(mac, ip, "rsu2", 1, 110.2))
        push_step(
            "2. Midway Handoff (Disassoc Delayed)",
            "Just past the 125m midpoint (t=10.2s), Car X claims rsu2, but rsu1 disassoc is delayed (r1=1.0, S=0.200) -> RECHECK.",
            car_x=127.5,
            car_rsu="rsu2",
            sim_time_s=10.2,
            packet_type="RECHECK",
            res=r_mig,
        )
        engine.record_disassociation(mac, "rsu1", 110.4)
        push_step(
            "3. Late Disassociation Arrives",
            "rsu1 disassociation arrives 0.2s later during delta_r=0.5s window.",
            car_x=130.0,
            car_rsu="rsu2",
            sim_time_s=10.4,
            packet_type="DISASSOC",
        )
        r_rec = engine.process_recheck(mac, 110.7)
        push_step(
            "4. Single Re-Check Resolves",
            "Re-evaluation sees r1=0.0, S'=0.000 < tau_low -> ACCEPT (zero false positive!).",
            car_x=133.8,
            car_rsu="rsu2",
            sim_time_s=10.7,
            packet_type="ACCEPT",
            res=r_rec,
        )
        r_ref2 = engine.process_event(HostEvent(mac, ip, "rsu2", 1, 120.0))
        push_step(
            "5. Driving Under RSU2",
            "Car X continues smoothly under rsu2 coverage to 250m -> REFRESH.",
            car_x=250.0,
            car_rsu="rsu2",
            sim_time_s=20.0,
            packet_type="REFRESH",
            res=r_ref2,
        )

    elif scenario == "A1":
        arp.set_reply(mac, True)
        flow.set_packet_delta(mac, 12)
        r_atk = engine.process_event(HostEvent(mac, "10.0.0.99", "rsu4", 3, 100.5))
        push_step(
            "2. A1 Naive Hijack Claim",
            "Attacker spoofs Car X at rsu4 (750m away) just 0.5s later! Victim replies to ARP probe (r2=1), active flow (r4=1), teleportation (r3=1), bad IP (r5=1) -> REJECT + DROP.",
            car_x=15.0,
            car_rsu="rsu1",
            sim_time_s=0.5,
            attacker_x=750.0,
            attacker_rsu="rsu4",
            packet_type="REJECT",
            res=r_atk,
        )

    elif scenario == "A2":
        arp.set_reply(mac, True)
        flow.set_packet_delta(mac, 10)
        r_atk = engine.process_event(HostEvent(mac, ip, "rsu2", 2, 109.8))
        push_step(
            "2. A2 Timing-Aware Hijack",
            "Attacker waits 9.8s so speed looks legal (r3=0.0), but victim is still near rsu1 (r1=1), answers ARP probe (r2=1), and has active flow (r4=1) -> REJECT.",
            car_x=40.0,
            car_rsu="rsu1",
            sim_time_s=9.8,
            attacker_x=250.0,
            attacker_rsu="rsu2",
            packet_type="REJECT",
            res=r_atk,
        )

    elif scenario == "A3":
        arp.set_reply(mac, True)
        flow.set_packet_delta(mac, 8)
        r_atk = engine.process_event(HostEvent(mac, ip, "rsu2", 2, 110.0))
        push_step(
            "2. A3 Neighbour-RSU Hijack",
            "Attacker at adjacent rsu2 spoofs Car X while Car X is still active at rsu1 (r1=1, r2=1, r4=1) -> REJECT.",
            car_x=50.0,
            car_rsu="rsu1",
            sim_time_s=10.0,
            attacker_x=250.0,
            attacker_rsu="rsu2",
            packet_type="REJECT",
            res=r_atk,
        )

    elif scenario == "A4":
        arp.set_reply(mac, False)  # Victim suppressed from replying to ARP probe
        flow.set_packet_delta(mac, 15)
        r_atk = engine.process_event(HostEvent(mac, ip, "rsu2", 2, 110.0))
        push_step(
            "2. A4 Victim Suppression Hijack",
            "Attacker suppresses Car X's ARP reply (r2=0.0), but old association (r1=1.0) and ongoing traffic flow (r4=1.0) still expose the hijack -> REJECT.",
            car_x=50.0,
            car_rsu="rsu1",
            sim_time_s=10.0,
            attacker_x=250.0,
            attacker_rsu="rsu2",
            packet_type="REJECT",
            res=r_atk,
        )

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    final_profile = engine.profile_store.get(mac)
    return {
        "scenario": scenario,
        "final_profile_rsu": final_profile.rsu_id if final_profile else None,
        "timeline": timeline,
    }


def make_handler(config: MAHLVConfig):
    """Create a request handler bound to MAHLVConfig."""

    class MAHLVRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep console clean during tests/demos

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                html_path = STATIC_DIR / "index.html"
                body = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/config":
                self._send_json(
                    {
                        "weights": asdict(config.weights),
                        "kinematics": asdict(config.kinematics),
                        "windows": asdict(config.windows),
                        "thresholds": asdict(config.thresholds),
                        "rsu_coordinates": config.rsu_coordinates,
                    }
                )
                return

            if self.path == "/api/benchmarks":
                e1 = [asdict(r) for r in run_e1_baseline_comparison(seed=42)]
                e4 = [asdict(r) for r in run_e4_delayed_disassoc(seed=42)]
                e6 = [asdict(r) for r in run_e6_weight_ablation(seed=42)]
                self._send_json({"e1": e1, "e4": e4, "e6": e6})
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path == "/api/simulate":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                    scenario = str(data.get("scenario", "benign"))
                    w_raw = data.get("weights")
                    cfg = config
                    if isinstance(w_raw, dict):
                        cfg = MAHLVConfig(
                            weights=WeightsConfig(**w_raw),
                            kinematics=config.kinematics,
                            windows=config.windows,
                            thresholds=config.thresholds,
                            logging=config.logging,
                            rsu_coordinates=config.rsu_coordinates,
                        )
                    result = simulate_scenario(scenario, cfg)
                    self._send_json(result)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return MAHLVRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8050,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> ThreadingHTTPServer:
    """Instantiate the MAHLV simulation HTTP server."""
    cfg = load_config(config_path)
    return ThreadingHTTPServer((host, port), make_handler(cfg))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MAHLV Interactive Web Simulation")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    args = parser.parse_args(argv)

    server = create_server(host=args.host, port=args.port, config_path=args.config)
    print(f"MAHLV Web Simulation running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
