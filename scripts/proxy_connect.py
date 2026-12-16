#!/usr/bin/env python3
"""SSH ProxyCommand: HTTP CONNECT through the VM's env proxy.

Usage: proxy_connect.py HOST PORT
Reads HTTPS_PROXY/https_proxy/HTTP_PROXY/http_proxy from the environment;
credentials are used only in the CONNECT request and never printed.
"""

import base64
import os
import select
import socket
import sys
from urllib.parse import unquote, urlparse


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: proxy_connect.py HOST PORT")
    target_host, target_port = sys.argv[1], int(sys.argv[2])
    proxy_url = (
        os.getenv("HTTPS_PROXY")
        or os.getenv("https_proxy")
        or os.getenv("HTTP_PROXY")
        or os.getenv("http_proxy")
    )
    if not proxy_url:
        raise SystemExit("no proxy in environment")
    proxy = urlparse(proxy_url)
    if not proxy.hostname or not proxy.port:
        raise SystemExit("invalid proxy in environment")

    sock = socket.create_connection((proxy.hostname, proxy.port), timeout=20)
    lines = [
        f"CONNECT {target_host}:{target_port} HTTP/1.1",
        f"Host: {target_host}:{target_port}",
    ]
    if proxy.username:
        user = unquote(proxy.username)
        password = unquote(proxy.password or "")
        token = base64.b64encode(f"{user}:{password}".encode()).decode()
        lines.append(f"Proxy-Authorization: Basic {token}")
    sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())

    response = b""
    while b"\r\n\r\n" not in response:
        chunk = sock.recv(4096)
        if not chunk:
            raise SystemExit("proxy closed during CONNECT")
        response += chunk
        if len(response) > 65536:
            raise SystemExit("proxy CONNECT response too large")
    status = response.split(b"\r\n", 1)[0].decode("iso-8859-1", "replace")
    if " 200" not in status:
        raise SystemExit(f"proxy CONNECT failed: {status}")
    leftover = response.split(b"\r\n\r\n", 1)[1]
    if leftover:
        sys.stdout.buffer.write(leftover)
        sys.stdout.buffer.flush()

    sock.setblocking(False)
    stdin_fd = sys.stdin.buffer.fileno()
    os.set_blocking(stdin_fd, False)
    while True:
        readable, _, _ = select.select([sock, stdin_fd], [], [], 60)
        if not readable:
            continue
        for source in readable:
            if source is sock:
                data = sock.recv(65536)
                if not data:
                    return
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
            else:
                data = os.read(stdin_fd, 65536)
                if not data:
                    sock.shutdown(socket.SHUT_WR)
                    return
                sock.sendall(data)


if __name__ == "__main__":
    main()
