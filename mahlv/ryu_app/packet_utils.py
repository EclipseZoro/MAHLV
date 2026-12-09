"""Pure-Python Ethernet/ARP/IPv4/DHCP packet parsing and ARP probe builder for OpenFlow."""

from __future__ import annotations

import ipaddress
import socket
import struct
from dataclasses import dataclass

from mahlv.core.models import normalize_mac

ETHERTYPE_IPV4 = 0x0800
ETHERTYPE_ARP = 0x0806
ETHERTYPE_VLAN = 0x8100

ARP_OP_REQUEST = 1
ARP_OP_REPLY = 2
DHCP_MSG_ACK = 5


@dataclass(frozen=True)
class ParsedPacket:
    """Extracted L2/L3/DHCP metadata from an OFPT_PACKET_IN raw frame."""

    src_mac: str
    dst_mac: str
    ethertype: int
    src_ip: str | None = None
    arp_opcode: int | None = None
    dhcp_ack_mac: str | None = None
    dhcp_ack_ip: str | None = None


def _mac_bytes_to_str(raw: bytes) -> str:
    return ":".join(f"{b:02x}" for b in raw)


def _mac_str_to_bytes(mac: str) -> bytes:
    parts = normalize_mac(mac).split(":")
    if len(parts) != 6:
        raise ValueError(f"Invalid MAC address: {mac}")
    return bytes(int(p, 16) for p in parts)


def _ip_bytes_to_str(raw: bytes) -> str:
    return str(ipaddress.IPv4Address(raw))


def _ip_str_to_bytes(ip: str) -> bytes:
    return socket.inet_aton(ip)


def _parse_dhcp_ack(udp_payload: bytes) -> tuple[str, str] | None:
    """Return (client_mac, assigned_ip) if udp_payload is a DHCP ACK, else None."""
    # Minimum BOOTP header (236 bytes) + 4-byte DHCP magic cookie (0x63825363)
    if len(udp_payload) < 240:
        return None
    op = udp_payload[0]
    if op != 2:  # BOOTREPLY
        return None
    if udp_payload[236:240] != b"\x63\x82\x53\x63":
        return None

    yiaddr = _ip_bytes_to_str(udp_payload[16:20])
    chaddr = _mac_bytes_to_str(udp_payload[28:34])

    idx = 240
    n = len(udp_payload)
    while idx < n:
        opt = udp_payload[idx]
        if opt == 255:  # End option
            break
        if opt == 0:  # Pad option
            idx += 1
            continue
        if idx + 1 >= n:
            break
        opt_len = udp_payload[idx + 1]
        val_start = idx + 2
        val_end = val_start + opt_len
        if val_end > n:
            break
        if opt == 53 and opt_len == 1 and udp_payload[val_start] == DHCP_MSG_ACK:
            return chaddr, yiaddr
        idx = val_end
    return None


def parse_packet(data: bytes) -> ParsedPacket | None:
    """Parse raw Ethernet frame bytes from OFPT_PACKET_IN into ParsedPacket."""
    if len(data) < 14:
        return None

    dst_mac = _mac_bytes_to_str(data[0:6])
    src_mac = _mac_bytes_to_str(data[6:12])
    ethertype = struct.unpack("!H", data[12:14])[0]
    offset = 14

    if ethertype == ETHERTYPE_VLAN:
        if len(data) < 18:
            return None
        ethertype = struct.unpack("!H", data[16:18])[0]
        offset = 18

    if ethertype == ETHERTYPE_ARP:
        if len(data) < offset + 28:
            return None
        arp_hdr = data[offset : offset + 28]
        _, _, _, _, opcode = struct.unpack("!HHBBH", arp_hdr[:8])
        spa = _ip_bytes_to_str(arp_hdr[14:18])
        return ParsedPacket(
            src_mac=src_mac,
            dst_mac=dst_mac,
            ethertype=ethertype,
            src_ip=spa,
            arp_opcode=opcode,
        )

    if ethertype == ETHERTYPE_IPV4:
        if len(data) < offset + 20:
            return None
        ihl = (data[offset] & 0x0F) * 4
        if ihl < 20 or len(data) < offset + ihl:
            return None
        proto = data[offset + 9]
        src_ip = _ip_bytes_to_str(data[offset + 12 : offset + 16])

        dhcp_mac: str | None = None
        dhcp_ip: str | None = None
        if proto == 17 and len(data) >= offset + ihl + 8:  # UDP
            udp_offset = offset + ihl
            sport, dport = struct.unpack("!HH", data[udp_offset : udp_offset + 4])
            if (sport == 67 and dport == 68) or (sport == 68 and dport == 67):
                ack = _parse_dhcp_ack(data[udp_offset + 8 :])
                if ack is not None:
                    dhcp_mac, dhcp_ip = ack

        return ParsedPacket(
            src_mac=src_mac,
            dst_mac=dst_mac,
            ethertype=ethertype,
            src_ip=src_ip,
            dhcp_ack_mac=dhcp_mac,
            dhcp_ack_ip=dhcp_ip,
        )

    return ParsedPacket(src_mac=src_mac, dst_mac=dst_mac, ethertype=ethertype)


def build_unicast_arp_probe(
    *,
    src_mac: str,
    src_ip: str,
    target_mac: str,
    target_ip: str,
) -> bytes:
    """Build a raw Ethernet + unicast ARP Request frame for old-location probing (FR3)."""
    eth_hdr = _mac_str_to_bytes(target_mac) + _mac_str_to_bytes(src_mac) + struct.pack("!H", ETHERTYPE_ARP)
    arp_payload = (
        struct.pack("!HHBBH", 1, ETHERTYPE_IPV4, 6, 4, ARP_OP_REQUEST)
        + _mac_str_to_bytes(src_mac)
        + _ip_str_to_bytes(src_ip)
        + _mac_str_to_bytes(target_mac)
        + _ip_str_to_bytes(target_ip)
    )
    return eth_hdr + arp_payload
