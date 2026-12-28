"""Admission and lifecycle hooks. The inference thread owns the device."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import threading
import time

MODEL_SHA = "7d026e7088605bf2cfa35c8e00985ab4284f6a02ef29e80c2d2465556a6309f7"
HIST_CAL = "5fd9112a37e68e25452b54b097364d9712d078527d2ae56dfe9cc73f26373635"


def write_once(run, name, payload):
    dst = run / name
    tmp = dst.with_suffix(".pending")
    with tmp.open("x", encoding="utf8") as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    tmp.rename(dst)


def require_routes(ctrl, pipeline):
    from performance import active
    bound = active()
    info = ctrl.info
    widths = list(range(1, 17))
    if (info["weights_sha256"] != (bound.sha if bound else MODEL_SHA) or info["card"] != "910B3"
            or info["parity_count"] != 8 or info["compact8"]["decoder_frames"] != 288
            or info["warm_shapes"] != widths or not info["exact8"]["exact"]
            or info["exact8"]["decoder_graphs"] != 109
            or ctrl.cfg.batch_size != 16 or ctrl.cfg.wait_ms != 0):
        raise RuntimeError("unexpected engine profile")
    settings = info["compact8"]["static11"]
    for w in widths:
        actual = settings["widths"][str(w)]
        expected = (w in (2, 5) or w >= 6, w in (3, 4) or w >= 6)
        if bound:
            expected = (actual["auto783"], actual["group18"]["auto783"])
        if (actual["use_int8"], actual["group18"]["chosen"]) != expected:
            raise RuntimeError(f"route drift at width {w}")
    fallback = os.environ["ASR812_FALLBACK"] == "1"
    if pipeline.pending is not None or pipeline.front.pending is not None:
        raise RuntimeError("warm-up left pending work")
    pipeline.select783()
    if (pipeline.arm783 != ("flow" if fallback else "stage")
            or pipeline.front.fold802.arm != ("A" if fallback else "D")
            or pipeline.front.ctrl.switch793 != "W"
            or pipeline.front.fold802.stats["ready"] != list(range(3, 16))):
        raise RuntimeError("encoder graph selection failed")
    info.update(route812="W_flow,A" if fallback else "W_stage,D",
                ports812=[ctrl.cfg.port, int(os.environ["ASR812_PORT_B"])],
                calibration_match804=settings["calibration_sha256"] == HIST_CAL)
    if bound:
        policy = pipeline.front.ctrl
        engine = pipeline.front.e
        if (not policy.registered or info["model"] != bound.key or info["route812"] != bound.route
                or info["calibration_inputs"] != bound.data.digest):
            raise RuntimeError("mismatched live execution binding")
        selected = {}
        for w in widths:
            item = settings["widths"][str(w)]
            pair = [policy.choice[w], pipeline.front.key(w) in policy.alt18]
            if pair != [item["use_int8"], item["group18"]["chosen"]]:
                raise RuntimeError(f"mismatched graph for width {w}")
            selected[str(w)] = pair
        info.update(registration=bound.ready(engine, dict(fc1=settings["calibration_sha256"],
                    fc1_and_g18=selected)), calibration_match804=None)
    elif info["calibration_paired"] and not info["calibration_match804"]:
        raise RuntimeError("unexpected peak digest for pinned calibration set")


def publish(ctrl):
    if ctrl.draining:
        raise InterruptedError("shutdown requested during warm-up")
    write_once(Path(os.environ["R781_DIR"]), "ready.json", ctrl.health())


class Replies:
    """Interrupt unfinished reads and flush admitted replies on both ports."""
    def __init__(self):
        self.gate = threading.Condition()
        self.count = 0
        self.clients = set()
        self.closed = False

    def attach(self, sock):
        with self.gate:
            if self.closed:
                return False
            self.clients.add(sock)
            return True

    def detach(self, sock):
        with self.gate:
            self.clients.remove(sock)
            if self.closed and not self.clients:
                self.gate.notify_all()

    @contextmanager
    def connection(self, sock):
        accepted = self.attach(sock)
        try:
            yield accepted
        finally:
            if accepted:
                self.detach(sock)

    @contextmanager
    def writing(self):
        with self.gate:
            accepted = not self.closed
            if accepted:
                self.count += 1
        try:
            yield accepted
        finally:
            if accepted:
                with self.gate:
                    self.count -= 1
                    if self.closed and self.count == 0:
                        self.gate.notify_all()

    def drain(self):
        # Each TCP write has its own 12 s timeout. A stuck client cannot hold
        # the owner indefinitely after both listeners stop.
        deadline = time.monotonic() + 15.
        with self.gate:
            self.closed = True
            clients = tuple(self.clients)
        # writing() covers the whole handler, including reading a partial
        # POST body. Wake those reads *before* waiting for the handlers.
        # The write half stays open for every admitted result.
        for sock in clients:
            try:
                sock.shutdown(socket.SHUT_RD)
            except OSError:
                pass  # connection already closed by the handler
        with self.gate:
            if not self.gate.wait_for(lambda: self.count == 0, deadline-time.monotonic()):
                raise TimeoutError("unflushed connection at shutdown")
            if not self.gate.wait_for(lambda: not self.clients, deadline-time.monotonic()):
                raise TimeoutError("unclosed connection at shutdown")
