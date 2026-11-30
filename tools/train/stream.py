"""Live link from a training run to Blender RT (text lines over TCP; the engine listens, the trainer connects).

Trainer -> engine:
    HELLO task=<name> envs=<n> view=<k> dt=<control dt> robot=<robot file, relative to the project>
    JOINTS <name>:<qpos address>:<type> ...         (type: free / hinge / slide / ball)
    STAT it=<i> steps=<total> sps=<steps/s> elapsed=<s> reward=<mean per step> eplen=<s> speed_err=<m/s>
         turn_err=<rad/s> falls=<fraction> term:<reward term>=<per-second rate> ...
    POSE <k> <qpos values...>                       (one of the viewed environments)
    LOG <text>
    DONE <checkpoint path>
Engine -> trainer:
    STOP                                            (save and stop)
    WEIGHT <reward key> <value>                     (a reward's weight from now on: tuning while it trains)
"""
from __future__ import annotations

import select
import socket


class Stream:
    def __init__(self, address: str):
        host, port = address.rsplit(":", 1)
        self.sock = socket.create_connection((host, int(port)), timeout=5.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(2.0)
        self.stop_requested = False
        self.weights: list[tuple[str, float]] = []  # received, not applied yet
        self.alive = True
        self._rx = b""

    def send(self, line: str):
        if not self.alive:
            return
        try:
            self.sock.sendall((line + "\n").encode("utf-8"))
        except OSError:
            self.alive = False  # the engine went away: keep training

    def poll(self):
        """Reads pending engine commands without blocking."""
        if not self.alive:
            return
        try:
            while select.select([self.sock], [], [], 0)[0]:
                chunk = self.sock.recv(4096)
                if not chunk:
                    self.alive = False
                    return
                self._rx += chunk
        except OSError:
            self.alive = False
            return
        while b"\n" in self._rx:
            line, self._rx = self._rx.split(b"\n", 1)
            parts = line.decode("utf-8", "replace").split()
            if parts == ["STOP"]:
                self.stop_requested = True
            elif len(parts) == 3 and parts[0] == "WEIGHT":
                try:
                    self.weights.append((parts[1], float(parts[2])))
                except ValueError:
                    pass

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass
        self.alive = False


def fmt(v: float) -> str:
    return f"{v:.6g}"
