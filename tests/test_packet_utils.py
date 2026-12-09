"""Unit tests for Ethernet/ARP/IPv4/DHCP packet parsing and unicast ARP probe builder."""

from __future__ import annotations

import socket
import struct

from mahlv.ryu_app.packet_utils import (
    ARP_OP_REPLY,
    ARP_OP_REQUEST,
    ETHERTYPE_ARP,
    ETHERTYPE_IPV4,
    build_unicast_arp_probe,
    parse_packet,
)


def test_build_and_parse_unicast_arp_probe() -> None:
    frame = build_unicast_arp_probe(
        src_mac="00:00:00:00:00:fe",
        src_ip="10.0.0.254",
        target_mac="aa:bb:cc:00:00:01",
        target_ip="10.0.0.1",
    )
    parsed = parse_packet(frame)
    assert parsed is not None
    assert parsed.src_mac == "00:00:00:00:00:fe"
    assert parsed.dst_mac == "aa:bb:cc:00:00:01"
    assert parsed.ethertype == ETHERTYPE_ARP
    assert parsed.arp_opcode == ARP_OP_REQUEST
    assert parsed.src_ip == "10.0.0.254"


def test_parse_arp_reply() -> None:
    eth = bytes.fromhex("0000000000feaabbcc0000010806")
    arp = (
        struct.pack("!HHBBH", 1, ETHERTYPE_IPV4, 6, 4, ARP_OP_REPLY)
        + bytes.fromhex("aabbcc000001")
        + socket.inet_aton("10.0.0.1")
        + bytes.fromhex("0000000000fe")
        + socket.inet_aton("10.0.0.254")
    )
    parsed = parse_packet(eth + arp)
    assert parsed is not None
    assert parsed.arp_opcode == ARP_OP_REPLY
    assert parsed.src_mac == "aa:bb:cc:00:00:01"
    assert parsed.src_ip == "10.0.0.1"


def test_parse_dhcp_ack() -> None:
    eth = bytes.fromhex("ffffffffffff0000000000fe0800")
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        20 + 8 + 244,
        1,
        0,
        64,
        17,
        0,
        socket.inet_aton("10.0.0.254"),
        socket.inet_aton("255.255.255.255"),
    )
    udp_hdr = struct.pack("!HHHH", 67, 68, 8 + 244, 0)

    bootp = bytearray(236)
    bootp[0] = 2  # BOOTREPLY
    bootp[16:20] = socket.inet_aton("10.0.0.55")  # yiaddr
    bootp[28:34] = bytes.fromhex("aabbcc000009")  # chaddr
    options = b"\x63\x82\x53\x63" + b"\x35\x01\x05" + b"\xff"  # Magic + Opt 53=DHCPACK + End

    parsed = parse_packet(eth + ip_hdr + udp_hdr + bytes(bootp) + options)
    assert parsed is not None
    assert parsed.ethertype == ETHERTYPE_IPV4
    assert parsed.dhcp_ack_mac == "aa:bb:cc:00:00:09"
    assert parsed.dhcp_ack_ip == "10.0.0.55"


def test_parse_truncated_frame_returns_none() -> None:
    assert parse_packet(b"\x00\x01\x02") is None
