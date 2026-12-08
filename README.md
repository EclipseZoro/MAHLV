# MAHLV — Mobility-Aware Host Location Verification

**B.E. Final Year Project**  
*Mobility-Aware Host Location Verification Against Host Location Hijacking in Software-Defined Wireless and Vehicular Networks*

## Overview
MAHLV is a lightweight, controller-agnostic defense mechanism against Host Location Hijacking (HLH) attacks in Software-Defined Wireless Networks (SDWN) and Software-Defined Vehicular Networks (SDVN). Instead of treating every host location change as a potential spoofed migration, MAHLV fuses five complementary verification signals—association consistency ($r_1$), old-location ARP probing ($r_2$), kinematic plausibility ($r_3$), flow continuity ($r_4$), and IP-MAC binding consistency ($r_5$)—against an $O(1)$ adaptive threshold engine.

## Architecture (NFR8 Portability)
The codebase strictly separates the pure-Python verification engine from controller-specific OpenFlow glue:
- `mahlv/core/` — Pure Python core verification engine (zero dependency on Ryu/POX/Floodlight).
- `mahlv/ryu_app/` — *(Phase 2)* Ryu OpenFlow 1.3 controller integration.
- `config/` — External YAML configuration for parameters and RSU topology coordinates.
- `tests/` — Comprehensive `pytest` unit and integration tests.

## Project Roadmap
- **Phase 1 (Current — Milestone 1):** Core data structures (`O(1)` lookup tables), YAML config loader, `ClaimDetector`, stateless signals (`r1`, `r3`, `r5`) + pluggable interfaces for (`r2`, `r4`), `ScoreFusion`, `AdaptiveThresholdManager` (`O(1)` running sums), `DecisionEngine` (including `RECHECK`), structured JSONL logger, CLI simulation demo, and full `pytest` suite.
- **Phase 2:** Ryu OpenFlow 1.3 controller app (`OFPT_PACKET_IN`, async `OFPT_PACKET_OUT` unicast ARP probe for `r2`, `OFPFlowStatsRequest` for `r4`, `OFPT_FLOW_MOD` drop rules).
- **Phase 3:** Mininet-WiFi + SUMO testbed scripts (4, 7, 10 RSUs; 50–200 stations) and Scapy attack scripts (`A1` Naive, `A2` Timing-aware, `A3` Neighbour-RSU, `A4` Victim suppression).
- **Phase 4:** Baselines (`B1` TopoGuard, `B2` SecureBinder, `B3` Gao & Xu, `B4` Random Forest), Experiments `E1–E6`, ablation studies, and POX controller port.
