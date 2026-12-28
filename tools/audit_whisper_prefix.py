"""Rebuild active prefix clocks, latency windows and counts without a model or a service.

Read the recorded build as data only. A successful audit is not a capacity verdict.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import fields
from hashlib import sha256
import json
import math
from operator import attrgetter
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import replay_whisper_prefix as replay
from model_shape import digest, duplicate_guard, identity, load, require

DUE_KEYS = ("due_ns", "side", "lane", "owner", "turn", "index", "samples", "first", "final", "next_ns")


def trace(archive, data, cfg):
    evidence = data["trace"]
    require(evidence["columns"] == [k.name for k in fields(replay.Event)], "wrong trace fields")
    limit = 64
    if "wide_listener_limit" in cfg:
        pins = cfg["ready_sha256"]
        require(type(cfg["wide_listener_limit"]) is int
                and cfg["wide_listener_limit"] - 4 in (128, 192, 256, *replay.LAB_PORTS)
                and type(cfg["engine"]) is dict and cfg["engine"].get("encoder_trial") == "short-graph"
                and type(pins) is list and len(pins) == len(set(pins)) == 2
                and all(re.fullmatch("[0-9a-f]{64}", p) for p in pins),
                "invalid short-window listener evidence")
        limit = cfg["wide_listener_limit"] - 4
    require(cfg.get("connections_per_port") == (limit if limit > 128 else None),
            "listener and replay connection limits disagree")
    require((cfg["driver"] == "quad-asyncio") == (limit in replay.LAB_PORTS)
            and (limit not in replay.LAB_PORTS or cfg.get("listener_transport") == "asyncio-http-v1"),
            "four-client listener selection differs")
    expected = replay.plan(cfg["samples"], cfg["lanes"], cfg["owners"], cfg["seconds"], cfg["seed"],
                           connections_per_port=limit)
    require(evidence["count"] == len(expected) and cfg["per_port"] == cfg["lanes"] // (2*cfg["owners"]),
            "wrong stream count or port split")
    last = defaultdict(int)
    broken = set()
    checksum = sha256()
    windows = defaultdict(lambda: [[], [], 0])
    source = archive / "events.jsonl"
    require(source.is_file() and not source.is_symlink(), "missing trace")
    # Reuse a strict decoder across JSONL records. Keep the same per-line
    # BOM handling, duplicate-key and number guards as model_shape.decode.
    def reject(v):
        raise ValueError("invalid JSON number " + v)

    decode = json.JSONDecoder(object_pairs_hook=duplicate_guard, parse_constant=reject).decode
    arrival = attrgetter(*DUE_KEYS)
    with source.open("rb") as src:
        for i, (raw, event) in enumerate(zip(src, expected, strict=True)):
            checksum.update(raw)
            values = decode(raw.decode("utf-8-sig"))
            require(type(values) is list and len(values) == len(evidence["columns"]), "incomplete request")
            row = replay.Event(*values)
            actual, planned = arrival(row), arrival(event)
            require(actual == planned and tuple(map(type, actual)) == tuple(map(type, planned)),
                    "different audio arrival")
            expected[i] = row
            cell = windows[row.due_ns // (30*replay.NS), row.side]
            cell[2] += int(row.error is not None)
            if row.sent_ns is None:
                require(row == event and (row.lane in broken or data["driver_failure"]), "unexplained omission")
                continue
            require(row.lane not in broken and type(row.reused) is bool
                    and all(type(v) is int for v in (row.sent_ns, row.wire_ns, row.end_ns))
                    and max(last[row.lane], row.due_ns) <= row.sent_ns <= row.wire_ns <= row.end_ns,
                    "invalid per-lane clock")
            last[row.lane] = row.end_ns
            if not row.reused or row.error == "invalid_reply" or row.status is None:
                broken.add(row.lane)
            if row.error is not None:
                require(isinstance(row.error, str) and row.error and row.error != "not_sent"
                        and row.serial_equal is None, "invalid failure")
                continue
            require(row.status == 200 and row.reused and type(row.nonempty) is bool and
                    ((row.final and row.nonempty and type(row.serial_equal) is bool)
                     or (not row.final and row.serial_equal is None)), "invalid delivered request")
            require(all(type(t) in (int, float) and math.isfinite(t) and t >= 0
                        for t in (row.queue_ms, row.backend_ms, row.server_ms))
                    and row.queue_ms + row.backend_ms <= row.server_ms + 1e-6
                    and row.server_ms <= (row.wire_ns - row.sent_ns)/1e6 + 2e-6, "invalid stage clock")
            if row.first or row.final:
                cell[int(row.final)].append(row.end_ns - row.due_ns)
    require(checksum.hexdigest() == evidence["sha256"], "trace changed")
    return expected, windows


def p95(ns):
    """Original nearest rank in integer nanoseconds, independent of replay.profile."""
    n = len(ns)
    return sorted(ns)[n - n//20 - 1] if n else None


def per_lane(events, lanes):
    """Whole-run diagnostics from validated events. Do not reinterpret a window verdict."""
    grouped = [[] for _ in range(lanes)]
    for e in events:
        grouped[e.lane].append(e)

    metrics = defaultdict(list)
    limits = dict(first=120, first_nonempty=120, final=200)

    def collect(label, values, planned):
        q = p95(values)
        limit = limits[label]*1_000_000
        within = q is not None and len(values) == planned and q <= limit
        late = any(t > limit for t in values)
        metrics[label].append((len(values), planned, q, within, late))
        return within, late

    failed = empty = expired = behind = passed = visible_passed = strict = 0
    for rows in grouped:
        initial = [e for e in rows if e.first]
        finals = [e for e in rows if e.final]
        visible = {}
        for e in rows:
            if not e.error and e.nonempty:
                visible.setdefault(e.turn, e.end_ns)
        # A valid empty prefix counts as a response. Visibility can cross a
        # 30-second boundary or arrive on the final, always on the same turn.
        first, first_late = collect("first", [e.end_ns-e.due_ns for e in initial if not e.error], len(initial))
        text, _ = collect("first_nonempty", [visible[e.turn]-e.due_ns for e in initial if e.turn in visible],
                          len(initial))
        final, final_late = collect("final", [e.end_ns-e.due_ns for e in finals if not e.error], len(finals))
        bad = any(e.error is not None or not e.reused for e in rows)
        blank = any(not e.error and not e.nonempty for e in initial)
        stale = any(not e.error and not e.final and e.end_ns >= e.next_ns for e in rows)
        lag = any(e.sent_ns is not None and e.sent_ns >= e.next_ns for e in rows)
        failed += bad
        empty += blank
        expired += stale
        behind += lag
        passed += not bad and first and final
        visible_passed += not bad and text and final
        strict += (not bad and first and text and final and
                   not (blank or stale or lag or first_late or final_late))

    result = dict(lanes=lanes, with_failed_requests=failed, with_empty_first=empty,
                  with_expired_preview=expired, sent_after_next_due=behind,
                  timing_pass=passed, timing_failed=lanes-passed,
                  visible_timing_pass=visible_passed, all_on_time=strict)
    for label, values in metrics.items():
        sizes = [n for n, *_ in values]
        observed = [q for _, _, q, _, _ in values if q is not None]
        result[label] = dict(limit_ms=limits[label], min_n=min(sizes), max_n=max(sizes),
                             no_samples=sizes.count(0), under_20=sum(0 < n < 20 for n in sizes),
                             with_missing=sum(n < planned for n, planned, *_ in values),
                             p95_within_limit=sum(within for _, _, _, within, _ in values),
                             worst_p95_ms=max(observed)/1e6 if observed else None,
                             with_late=sum(late for *_, late in values))
    return result


def preview_report(cfg, shutdown, events, accounted):
    """Count explicitly marked first requests only on owners that actually drained."""
    engine = cfg.get("engine", {})
    if "preview_boost_ms" not in engine:
        require(all("preview" not in x for x in shutdown), "unexpected first-preview statistics")
        return {}
    boost = engine["preview_boost_ms"]
    require(type(boost) is int and 1 <= boost <= 24 and engine.get("eager_frontend") == "npu-dft"
            and engine.get("encoder_trial") == "short-graph" and engine.get("decoder_trial") == "vector-graph"
            and 2 <= engine["batch_size"] <= 20, "unexpected first-preview plan")
    received = promoted = 0
    for i, record in enumerate(shutdown):
        if not record["verified"]:
            continue
        counts = record["preview"]
        n, moved = counts["first_previews"], counts["first_promotions"]
        statuses = Counter(e.status for e in events if e.owner == i and e.first)
        known = sum(statuses[k] for k in (200, 422, 504))
        require(type(n) is int and type(moved) is int and 0 <= moved <= n
                and known <= n <= known + statuses[None], "first-preview receipts disagree")
        received += n
        promoted += moved
    return dict(preview_boost_ms=boost, first_previews=received, first_promotions=promoted,
                preview_counts_verified=accounted)


def early_report(cfg, shutdown, events, accounted):
    """Check per-owner evidence before aggregating. Historical archives have no early receipt."""
    engine = cfg.get("engine", {})
    mode = replay.early_mode(engine)
    if mode is None:
        require(all("early_eos" not in record for record in shutdown), "early EOS was not selected")
        return {}
    pins = cfg["ready_sha256"]
    require(len(pins) == cfg["owners"] == len(set(pins))
            and all(re.fullmatch("[0-9a-f]{64}", pin) for pin in pins), "invalid early EOS owners")
    totals, exits = Counter(), set()
    for i, record in enumerate(shutdown):
        if record["verified"] is not True:
            require("early_eos" not in record, "unverified early EOS counts")
            continue
        proof = record.get("early_eos")
        require(type(proof) is dict and set(proof) == {"mode", "ready_sha256", "exit_sha256", "counts"}
                and proof["mode"] == mode and proof["ready_sha256"] == pins[i]
                and re.fullmatch("[0-9a-f]{64}", proof["exit_sha256"]) and proof["exit_sha256"] not in exits,
                "missing or different early EOS receipt")
        exits.add(proof["exit_sha256"])
        replay.check_early_counts(mode, engine["batch_size"], proof["counts"], record["widths"], events, i)
        totals.update(proof["counts"])
    evidence = dict(mode=mode, verified=accounted)
    if accounted:
        evidence["counts"] = dict(totals)
    return dict(early_eos=evidence)


def port_clocks(cfg, clocks, events):
    """Reconstruct the independent counts from the checked trace, one socket per lane."""
    require(cfg["owners"] == 2 and cfg["connections_per_port"] in replay.LAB_PORTS
            and len(clocks) == 4 and len({c["pid"] for c in clocks}) == 4,
            "need four distinct port clients")
    lanes = [[] for _ in range(cfg["lanes"])]
    for event in events:
        lanes[event.lane].append(event)
    for i, process in enumerate(clocks):
        owner, side = divmod(i, 2)
        require(all(type(process[k]) is int for k in ("owner", "side", "pid", "lanes", "events",
                    "verified_ns", "received_ns", "epoch_ns", "completed_ns"))
                and process["pid"] > 0 and process["owner"] == owner and process["side"] == side
                and process["lanes"] == len(process["lane_counts"]) == cfg["per_port"]
                and process["epoch_ns"] == clocks[0]["epoch_ns"]
                and 0 < process["verified_ns"] <= process["epoch_ns"] <= process["received_ns"]
                < process["epoch_ns"] + 500_000_000 <= process["completed_ns"], "invalid listener epoch")
        expected = []
        for lane in range(i, cfg["lanes"], 4):
            rows = lanes[lane]
            require(rows and all(e.owner == owner and e.side == side for e in rows), "wrong lane owner")
            expected.append(dict(lane=lane, planned=len(rows), sent=sum(e.sent_ns is not None for e in rows),
                replied=sum(e.status is not None for e in rows), failed=sum(e.error is not None for e in rows),
                first=sum(e.first for e in rows), final=sum(e.final for e in rows),
                first_due_ns=rows[0].due_ns, first_sent_ns=rows[0].sent_ns,
                last_end_ns=next((e.end_ns for e in reversed(rows) if e.end_ns is not None), None)))
        require(identity(expected) == identity(process["lane_counts"])
                and process["events"] == sum(r["planned"] for r in expected), "port lane counts differ")
        span = process["completed_ns"] - process["epoch_ns"] - 500_000_000
        require(all(r["last_end_ns"] is None or r["last_end_ns"] <= span for r in expected),
                "client ended before its final reply")


def check(archive, *, root=ROOT, client_sha256=None, summary_sha256=None):
    replay.PHASE = "summary"
    summary = archive / "summary.json"
    pin = digest(summary)
    require(summary_sha256 is None or summary_sha256 == pin, "summary changed")
    data = load(summary)
    cfg = load(archive / "plan.json")
    client = digest(replay.__file__)
    require(identity(data["plan"]) == identity(cfg) and cfg["schema"] == replay.SCHEMA
            and cfg["experimental"] is True and cfg["rate"] == replay.RATE
            and cfg["driver"] in ("threads", "asyncio", "dual-threads", "dual-asyncio", "quad-asyncio")
            and cfg["client_sha256"] == (client if client_sha256 is None else client_sha256),
            "changed client or plan")
    replay.PHASE = "trace"
    events, windows = trace(archive, data, cfg)
    extended = {}
    if cfg["driver"] == "quad-asyncio":
        require(not data["driver_failure"], "four-port replay did not finish")
        port_clocks(cfg, data["client_processes"], events)
        extended["port_clocks_verified"] = True
    if cfg["driver"].startswith("dual-") and not data["driver_failure"]:
        clocks = data["client_processes"]
        counts = Counter(e.owner for e in events)
        require(cfg["owners"] == len(clocks) == 2 and cfg["connections_per_port"] in (192, 256)
                and clocks[0]["epoch_ns"] == clocks[1]["epoch_ns"] and
                all(c["owner"] == j and c["lanes"] * 2 == cfg["lanes"] and c["events"] == counts[j]
                    and 0 < c["verified_ns"] <= c["epoch_ns"] <= c["received_ns"] < c["epoch_ns"] + 500_000_000
                    for j, c in enumerate(clocks)), "invalid common client epoch")
    replay.PHASE = "counts"
    stats = replay.summarize(events, cfg["seconds"], cfg["owners"])
    require(identity(stats) == identity({k: data[k] for k in stats}), "aggregate mismatch")
    for row in data["windows"]:
        first, final, errors = windows[row["start_s"]//30, row["side"]]
        a, b = p95(first), p95(final)
        ok = bool(not errors and a is not None and b is not None and a <= 120_000_000 and b <= 200_000_000)
        require(row["timing_pass"] is ok, "window verdict mismatch")
    shutdown = data["shutdown"]
    if shutdown:
        require(len(shutdown) == cfg["owners"] and
                identity(shutdown) == identity(load(archive / "shutdown.json")), "wrong shutdown receipts")
        calls = Counter(e.owner for e in events if e.status in (200, 422))
        for owner, receipt in enumerate(shutdown):
            if receipt["verified"]:
                widths = receipt["widths"]
                require(all(str(int(w)) == w and int(w) > 0 and type(n) is int and n > 0 for w, n in widths.items())
                        and sum(int(w)*n for w, n in widths.items()) == calls[owner],
                        "batch widths do not explain responses")
    accounted = bool(shutdown and all(z["verified"] is True for z in shutdown))
    require(data["dedicated_counts_verified"] is accounted, "wrong shutdown claim")
    if cfg["driver"] == "quad-asyncio":
        require(accounted and len({s["exit_sha256"] for s in shutdown}) == 2,
                "four-port lab requires two independent owner receipts")
        for receipt in shutdown:
            peaks = receipt["peak_connections"]
            require(re.fullmatch("[0-9a-f]{64}", receipt["exit_sha256"])
                    and type(peaks) is list and len(peaks) == 2 and
                    all(type(n) is int and cfg["per_port"] <= n <= cfg["wide_listener_limit"] for n in peaks),
                    "insufficient simultaneous physical connections")
    early = early_report(cfg, shutdown, events, accounted)
    early.update(preview_report(cfg, shutdown, events, accounted))
    totals = stats["total"]
    if data["quality"] is not None:
        counts = data["quality"]["overall"]
        require(counts.get("finals", 0) == totals["final"]["n"]
                and counts.get("different_from_native", 0) == totals["serial_mismatch"],
                "final comparisons do not sum")
        if "different_words" in counts:
            require(0 <= counts["different_words"] <= counts["different_text"] <= totals["serial_mismatch"]
                    and 0 <= counts["different_tokens"] <= totals["serial_mismatch"]
                    <= counts["different_text"] + counts["different_tokens"], "invalid drift counts")
    else:
        require(data["driver_failure"], "missing final comparisons")

    def same(name, key):
        path = root / name
        return path.is_file() and not path.is_symlink() and cfg[key] == digest(path)

    return dict(**early, **extended, clock_and_counts=True, summary_sha256=pin, same_client=cfg["client_sha256"] == client,
                same_protocol_build=same("tools/replay_online.py", "protocol_sha256"),
                same_runtime_build=same("app/SHA256SUMS", "runtime_sha256"),
                driver_failed=bool(data["driver_failure"]), dedicated_counts_verified=accounted,
                events=len(events), failed=totals["failed"], no_http_reply=totals["no_http_reply"],
                per_lane=per_lane(events, cfg["lanes"]),
                first=totals["first"], first_nonempty=totals["first_nonempty"], final=totals["final"],
                serial_mismatch=totals["serial_mismatch"], paired_pass=stats["paired_pass"],
                paired_total=stats["paired_total"], physical_pass=stats["physical_pass"],
                physical_total=stats["physical_total"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path, help="completed prefix replay directory")
    parser.add_argument("--root", type=Path, default=ROOT, help="recorded build for digest comparison only")
    parser.add_argument("--client-sha256", help="independently trusted same-schema replay client SHA256")
    parser.add_argument("--summary-sha256", help="trusted original summary SHA256")
    args = parser.parse_args()
    try:
        result = check(args.archive, root=args.root, client_sha256=args.client_sha256,
                       summary_sha256=args.summary_sha256)
    except (OSError, KeyError, IndexError, ValueError, TypeError, RecursionError, OverflowError) as exc:
        print(json.dumps(replay.diagnose(exc)), file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
