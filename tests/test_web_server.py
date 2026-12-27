"""Integration tests for the MAHLV interactive web simulation server."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from mahlv.web.server import create_server


@pytest.fixture()
def live_server_url():
    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2.0)


def test_web_index_and_config(live_server_url: str) -> None:
    with urllib.request.urlopen(f"{live_server_url}/") as resp:
        assert resp.status == 200
        html = resp.read().decode("utf-8")
        assert "MAHLV" in html

    with urllib.request.urlopen(f"{live_server_url}/api/config") as resp:
        assert resp.status == 200
        cfg = json.loads(resp.read().decode("utf-8"))
        assert "rsu1" in cfg["rsu_coordinates"]
        assert cfg["thresholds"]["tau_floor"] == 0.35


@pytest.mark.parametrize(
    "scenario,expected_final_rsu,expected_last_decision",
    [
        ("benign", "rsu2", "ACCEPT"),
        ("delayed", "rsu2", "ACCEPT"),
        ("A1", "rsu1", "REJECT"),
        ("A2", "rsu1", "REJECT"),
        ("A3", "rsu1", "REJECT"),
        ("A4", "rsu1", "REJECT"),
    ],
)
def test_web_simulate_all_scenarios(
    live_server_url: str,
    scenario: str,
    expected_final_rsu: str,
    expected_last_decision: str,
) -> None:
    req = urllib.request.Request(
        f"{live_server_url}/api/simulate",
        data=json.dumps({"scenario": scenario}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["final_profile_rsu"] == expected_final_rsu
        decisions = [s.get("decision") for s in data["timeline"] if s.get("decision")]
        assert decisions[-1] == expected_last_decision


def test_web_benchmarks_and_bad_scenario(live_server_url: str) -> None:
    with urllib.request.urlopen(f"{live_server_url}/api/benchmarks") as resp:
        assert resp.status == 200
        bench = json.loads(resp.read().decode("utf-8"))
        assert len(bench["e1"]) == 5
        assert len(bench["e4"]) == 2
        assert len(bench["e6"]) == 8

    bad_req = urllib.request.Request(
        f"{live_server_url}/api/simulate",
        data=json.dumps({"scenario": "INVALID"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(bad_req)
    assert exc_info.value.code == 400
