"""Check both loopback owners after launch. Safe to run with python -IBS."""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import re
import signal
import sys

MAX = 4 << 20


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique(items):
    result = dict(items)
    require(len(result) == len(items), "duplicate field")
    return result


def nonfinite(_):
    raise ValueError("nonfinite JSON value")


def record(raw):
    require(0 < len(raw) <= MAX, "invalid record size")
    item = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=nonfinite)
    require(type(item) is dict, "expected a JSON object")
    return item


def request(port, path):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=1.5)
    try:
        client.request("GET", path, headers={"Connection": "close"})
        response = client.getresponse()
        require(response.status == 200, "listener not ready")
        values = response.headers.get_all("Content-Length", [])
        require(len(values) == 1 and re.fullmatch(r"[0-9]{1,8}", values[0])
                and 0 < int(values[0]) <= MAX and "Transfer-Encoding" not in response.headers
                and response.headers.get_content_type() == "application/json", "invalid reply headers")
        data = response.read(MAX+1)
        require(len(data) == int(values[0]), "truncated reply")
        return record(data)
    finally:
        client.close()


def check_health(info, ready, side):
    """Verify one general listener for deployment, replay or model validation."""
    plan = ready.get("execution_plan", {})
    require(type(plan) is dict, "invalid launch plan")
    lane = "shared" if plan.get("engine") == "eager" else side
    maximum = 480000
    if "short_window" in plan:
        # Isolated Python omits the script directory. Support source and flattened installs.
        app = str(Path(__file__).resolve().parent)
        if app not in sys.path:
            sys.path.insert(0, app)
        import av_paths
        from models.whisper.short_window import MAX_SAMPLES
        maximum = MAX_SAMPLES
    require(info.get("ready") is True and type(info.get("pid")) is int and info["pid"] == ready["pid"]
            and info.get("mode") == ready["mode"] and info.get("languages") == ready["languages"]
            and type(info.get("max_samples")) is int and info["max_samples"] == maximum
            and info.get("lane") == lane and type(info["lane"]) is type(lane),
            "listener does not belong to the ready owner")


def check(ready):
    require(("ports" in ready) != ("ports812" in ready), "ambiguous listener profile")
    short = "ports812" in ready
    ports = ready["ports812" if short else "ports"]
    require(type(ports) is list and len(ports) == 2
            and all(type(p) is int and 1 <= p <= 65535 for p in ports)
            and ports[0] != ports[1], "expected two distinct loopback ports")
    if short:
        require(ready.get("state") == "ready" and type(ready.get("run_id")) is str
                and re.fullmatch(r"serve-[a-f0-9]{32}", ready["run_id"])
                and ready.get("route812") in ("W_flow,A", "W_stage,D")
                and type(ready.get("model")) is str and ready["model"], "invalid short owner")
    else:
        require(type(ready.get("pid")) is int and ready["pid"] > 0
                and type(ready.get("mode")) is str and ready["mode"]
                and type(ready.get("languages")) is list and ready["languages"]
                and all(type(v) is str and re.fullmatch("[a-z]{2,3}", v) for v in ready["languages"]),
                "invalid general owner")
    for i, port in enumerate(ports):
        reply = request(port, "/readyz" if short else "/healthz")
        if short:
            require(all(reply.get(k) == ready[k] for k in ("state", "run_id", "model", "ports812", "route812"))
                    and all(type(p) is int for p in reply["ports812"]), "short owner mismatch")
        else:
            check_health(reply, ready, i)
    return ports


def expired(*_):
    raise TimeoutError("health deadline expired")


def main(path):
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(5)
    try:
        require(not path.is_symlink() and path.is_file(), "missing launch record")
        with path.open("rb") as source:
            ready = record(source.read(MAX+1))
        print("Loopback ports", check(ready))
    except (OSError, ValueError, RecursionError, http.client.HTTPException) as exc:
        print("Service is not ready", type(exc).__name__, file=sys.stderr)
        return 1
    finally:
        signal.alarm(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])) if len(sys.argv) == 2 else 2)
