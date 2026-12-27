# MAHLV — Mobility-Aware Host Location Verification

**B.E. Final Year Project**  
*Mobility-Aware Host Location Verification Against Host Location Hijacking in Software-Defined Wireless and Vehicular Networks*

## Overview
MAHLV is a lightweight, controller-agnostic defense mechanism against Host Location Hijacking (HLH) attacks in Software-Defined Wireless Networks (SDWN) and Software-Defined Vehicular Networks (SDVN). Instead of treating every host location change as a potential spoofed migration, MAHLV fuses five complementary verification signals—association consistency ($r_1$), old-location ARP probing ($r_2$), kinematic plausibility ($r_3$), flow continuity ($r_4$), and IP-MAC binding consistency ($r_5$)—against an $O(1)$ adaptive threshold engine.

## Architecture (NFR8 Portability)
The codebase strictly separates the pure-Python verification engine from controller-specific OpenFlow glue:
- `mahlv/core/` — Pure Python core verification engine (zero dependency on Ryu/POX).
- `mahlv/ryu_app/` — Ryu OpenFlow 1.3 controller integration (`MAHLVRyuApp`, `MAHLVControllerCore`).
- `mahlv/pox_app/` — POX OpenFlow 1.0 controller port (`MAHLVPoxCore`, `launch`).
- `mahlv/testbed/` — Mininet-WiFi / SUMO highway topology builder & `A1–A4` scenario simulator.
- `mahlv/eval/` — `B1–B4` baselines and 10-seed Section VIII evaluation suite (`E1–E6` + ROC/PR sweep).
- `mahlv/web/` — Interactive light-theme web simulation UI wired to `MAHLVEngine`.
- `config/` — External YAML configuration (`config/mahlv_default.yaml`).
- `tests/` — 59 automated `pytest` unit and integration tests.

---

## What Is Done (Windows / Pure-Python & Evaluation Harness)
- **Phase 1 (Core Engine):** `O(1)` hash-table stores (`HostProfileStore`, `AssociationTable`, `DHCPBindingTable`, `PendingRecheckTable`), YAML/JSON config loader + Proposition 1 validator, `ClaimDetector`, signals `r1..r5`, `ScoreFusion`, `O(1)` `AdaptiveThresholdManager`, `MAHLVEngine` (`ACCEPT`, `RECHECK`, `REJECT`, `REJECT_SHORT`), JSONL `DecisionLogger`, and CLI demo (`python -m mahlv.cli_demo`).
- **Phase 2 (Ryu OpenFlow 1.3):** Ethernet/VLAN/ARP/IPv4/DHCP ACK parser, unicast ARP probe builder (`OFPT_PACKET_OUT`), `OFPFlowStatsRequest`/`Reply` adapter, `OFPT_FLOW_MOD` drop-rule enforcement, and `MAHLVRyuApp`.
- **Phase 3 (Testbed & Scenarios):** Highway topology generator (`4, 7, 10` RSUs; `50–200` stations) and trace-level `A1–A4` adversarial + mobility scenario simulator.
- **Phase 4 (Evaluation & POX Portability):** `B1` (TopoGuard-style), `B2` (SecureBinder-style), `B3` (Gao & Xu), `B4` (Random Forest), full 10-seed held-out (`200–209`) `E1–E6` benchmark suite + ROC/PR sweep (`python -m mahlv.eval.experiments --protocol section8`), and POX OpenFlow 1.0 controller port (`mahlv/pox_app/`).
- **Interactive Web Simulation:** Light-theme real-time highway & car simulation (`python -m mahlv.web.server` $\rightarrow$ `http://127.0.0.1:8050`).
- **Automated Tests:** All **59 `pytest` tests** pass (`pytest -v`).

---

## What Is Remaining for Linux (Live Emulation)
Everything in the software evaluation harness, core engine, and controller bindings is complete. The only remaining step requires **Ubuntu Linux**:
1. **Live Mininet-WiFi + SUMO + OpenFlow Emulation:** Running `MAHLVRyuApp` (or POX) against live virtual OVS access points (`mn_wifi`) and real SUMO vehicle mobility traces to capture live OpenFlow packet-in/probe latencies and wireless association events (replacing the software harness stubs).

---

## Procedure to Run Live Emulation on Ubuntu Linux

### 1. Prerequisites (Ubuntu 20.04 / 22.04 recommended)
Install Mininet-WiFi, SUMO, and Ryu:
```bash
sudo apt update && sudo apt install -y git python3-pip python3-venv sumo sumo-tools
git clone https://github.com/intrig-unicamp/mininet-wifi.git
cd mininet-wifi && sudo util/install.sh -Wlnfv
cd ..
```

### 2. Clone MAHLV & Install Dependencies
```bash
git clone https://github.com/EclipseZoro/MAHLV.git
cd MAHLV
pip3 install -r requirements.txt
pip3 install ryu
```

### 3. Verify Unit Tests on Linux
```bash
pytest -v
```

### 4. Start the MAHLV Ryu OpenFlow 1.3 Controller (Terminal 1)
```bash
ryu-manager mahlv/ryu_app/mahlv_ryu_app.py
```
*(Optional: set `MAHLV_CONFIG=/path/to/custom.yaml` to override `config/mahlv_default.yaml`.)*

### 5. Launch the Mininet-WiFi Highway Topology (Terminal 2)
Run a 4-RSU, 50-station (or 7/10 RSU, 100/200 station) topology connected to the Ryu controller on `127.0.0.1:6653`:
```bash
sudo python3 -c "
from mahlv.testbed.topology import generate_highway_topology, build_mininet_wifi_network
spec = generate_highway_topology(num_rsus=4, num_stations=50)
net = build_mininet_wifi_network(spec, controller_ip='127.0.0.1', controller_port=6653)
net.start()
net.CLI()
net.stop()
"
```
*(To attach SUMO mobility, pass `use_sumo=True, sumo_config='path/to/highway.sumocfg'` to `build_mininet_wifi_network(...)`.)*

### 6. Inspect Live Decision Logs
MAHLV writes structured JSONL verification records (`r1..r5`, `S`, `tau_low`, `tau_high`, `decision`, `latency_ms`) to:
```bash
cat logs/mahlv_decisions.jsonl
```
