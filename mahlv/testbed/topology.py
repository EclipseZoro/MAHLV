"""Mininet-WiFi and SUMO topology generator for 4, 7, and 10 RSU highway scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mahlv.core.config import KinematicsConfig, MAHLVConfig


@dataclass(frozen=True)
class TopologySpec:
    """Specification of an SDVN highway topology."""

    num_rsus: int
    num_stations: int
    rsu_coordinates: dict[str, tuple[float, float]]
    coverage_radius_m: float = 150.0
    shared_interface: bool = True
    highway_length_m: float = 1000.0


def generate_highway_topology(
    num_rsus: int = 4,
    num_stations: int = 50,
    spacing_m: float = 250.0,
    coverage_radius_m: float = 150.0,
    shared_interface: bool = True,
) -> TopologySpec:
    """Generate a linear highway RSU topology (e.g., 4, 7, or 10 RSUs; 50-200 stations)."""
    if num_rsus < 2:
        raise ValueError("num_rsus must be >= 2.")
    if num_stations < 1:
        raise ValueError("num_stations must be >= 1.")
    if spacing_m <= 0.0 or coverage_radius_m <= 0.0:
        raise ValueError("spacing_m and coverage_radius_m must be > 0.")

    coords: dict[str, tuple[float, float]] = {}
    for idx in range(1, num_rsus + 1):
        coords[f"rsu{idx}"] = ((idx - 1) * spacing_m, 0.0)

    return TopologySpec(
        num_rsus=num_rsus,
        num_stations=num_stations,
        rsu_coordinates=coords,
        coverage_radius_m=coverage_radius_m,
        shared_interface=shared_interface,
        highway_length_m=(num_rsus - 1) * spacing_m,
    )


def topology_to_mahlv_config(
    spec: TopologySpec,
    base_config: MAHLVConfig | None = None,
) -> MAHLVConfig:
    """Convert a TopologySpec into a validated MAHLVConfig."""
    base = base_config or MAHLVConfig()
    return MAHLVConfig(
        weights=base.weights,
        kinematics=KinematicsConfig(
            v_max=base.kinematics.v_max,
            R_c=spec.coverage_radius_m,
            rho=base.kinematics.rho,
        ),
        windows=base.windows,
        thresholds=base.thresholds,
        logging=base.logging,
        rsu_coordinates=dict(spec.rsu_coordinates),
    )


def build_mininet_wifi_network(
    spec: TopologySpec,
    controller_ip: str = "127.0.0.1",
    controller_port: int = 6653,
    use_sumo: bool = False,
    sumo_config: str | None = None,
) -> Any:
    """Build a Mininet-WiFi network (with optional SUMO mobility) on Linux.

    Requires `mn_wifi` (Mininet-WiFi) installed on Linux.
    """
    try:
        from mn_wifi.net import Mininet_wifi  # type: ignore[import-not-found]
        from mn_wifi.node import OVSKernelAP  # type: ignore[import-not-found]
        from mininet.node import RemoteController  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Mininet-WiFi (mn_wifi) is required to build a live emulated network."
        ) from exc

    net = Mininet_wifi(controller=RemoteController, accessPoint=OVSKernelAP)
    net.addController("c0", controller=RemoteController, ip=controller_ip, port=controller_port)

    aps = []
    for idx, (rsu_id, (x, y)) in enumerate(spec.rsu_coordinates.items(), start=1):
        ap = net.addAccessPoint(
            rsu_id,
            ssid=f"mahlv-{rsu_id}" if not spec.shared_interface else "mahlv-sdvn",
            mode="g",
            channel="1" if spec.shared_interface else str((idx % 11) + 1),
            position=f"{x},{y},0",
            range=spec.coverage_radius_m,
        )
        aps.append(ap)

    for sta_idx in range(1, spec.num_stations + 1):
        mac = f"02:00:00:00:{(sta_idx >> 8) & 0xFF:02x}:{sta_idx & 0xFF:02x}"
        net.addStation(
            f"car{sta_idx}",
            mac=mac,
            ip=f"10.0.{(sta_idx >> 8) & 0xFF}.{sta_idx & 0xFF}/16",
            position=f"{(sta_idx % max(1, int(spec.highway_length_m)))},0,0",
        )

    net.configureWifiNodes()
    for i in range(len(aps) - 1):
        net.addLink(aps[i], aps[i + 1])

    if use_sumo and sumo_config:
        from mn_wifi.sumo.runner import sumo  # type: ignore[import-not-found]

        net.useExternalProgram(program=sumo, port=8813, config_file=sumo_config)

    return net
