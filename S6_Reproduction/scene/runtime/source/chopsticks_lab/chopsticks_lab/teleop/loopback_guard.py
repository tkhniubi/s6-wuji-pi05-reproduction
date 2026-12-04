"""Process-local enforcement for explicitly local media smoke/services.

Import is inert. Installing is irreversible for the current process only;
external video mode must never install this hook. No SDK or socket creation.
"""
from __future__ import annotations

import ipaddress
import socket
import sys


def audit_loopback_socket(event, values):
    if event not in ("socket.bind", "socket.connect", "socket.sendto", "socket.getaddrinfo"):
        return
    if event == "socket.getaddrinfo":
        host = values[0]
    else:
        if getattr(values[0], "family", None) == socket.AF_UNIX:
            return  # Local OS IPC is not an IP destination.
        address = values[1]
        if not isinstance(address, tuple) or not address:
            raise RuntimeError("local media guard requires an explicit loopback IP")
        host = address[0]
    if isinstance(host, bytes):
        host = host.decode("ascii")
    try:
        allowed = isinstance(host, str) and ipaddress.ip_address(host).is_loopback
    except ValueError:
        allowed = False
    if not allowed:
        raise RuntimeError("local media guard refused non-loopback socket operation: " + event)


def install_loopback_guard():
    sys.addaudithook(audit_loopback_socket)
