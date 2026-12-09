"""Unit tests for Mininet-WiFi / SUMO highway topology generator."""

from __future__ import annotations

import pytest

from mahlv.testbed.topology import (
    build_mininet_wifi_network,
    generate_highway_topology,
    topology_to_mahlv_config,
)


@pytest.mark.parametrize("num_rsus,num_stations", [(4, 50), (7, 100), (10, 200)])
def test_generate_highway_topologies(num_rsus: int, num_stations: int) -> None:
    spec = generate_highway_topology(num_rsus=num_rsus, num_stations=num_stations)
    assert len(spec.rsu_coordinates) == num_rsus
    assert spec.num_stations == num_stations
    assert spec.rsu_coordinates["rsu1"] == (0.0, 0.0)
    assert spec.rsu_coordinates[f"rsu{num_rsus}"] == ((num_rsus - 1) * 250.0, 0.0)

    cfg = topology_to_mahlv_config(spec)
    assert len(cfg.rsu_coordinates) == num_rsus
    assert cfg.kinematics.R_c == spec.coverage_radius_m


def test_invalid_topology_params_raise() -> None:
    with pytest.raises(ValueError):
        generate_highway_topology(num_rsus=1)
    with pytest.raises(ValueError):
        generate_highway_topology(num_rsus=4, num_stations=0)


def test_build_mininet_wifi_requires_mn_wifi_on_windows() -> None:
    spec = generate_highway_topology(num_rsus=4, num_stations=50)
    with pytest.raises(RuntimeError, match="Mininet-WiFi"):
        build_mininet_wifi_network(spec)
