"""Read a bounded batch sidecar twice, once at drain and again from the original archive."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math
import re

from model_shape import canonical, decode, identity, require
from models.whisper.greedy import DecoderWork
from replay_online import closed_reply
from serving.batch_trace import MAX_ROWS, NAME, STAGES, VERSION

HEX = re.compile("[0-9a-f]{64}")
MAX_LINE = 4096
MAX_BYTES = 512 * MAX_ROWS


def request(session):
    return dict(version=VERSION, max_rows=MAX_ROWS, session_sha256=identity(session))


def position(response, event):
    """Allow-list the only diagnostic response fields retained in a client event."""
    data = response.get("batch_position")
    if data is not None:
        require(type(data) is list and len(data) == 4 and type(data[-1]) is str and HEX.fullmatch(data[-1])
                and all(type(i) is int and 0 <= i < MAX_ROWS for i in data[:3]),
                "invalid physical row receipt")
        event["batch_position"] = [*data, len(response["tokens"])]


def lines(path, batches):
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= min(batches * MAX_LINE, MAX_BYTES),
            "missing or oversized batch trace")
    with path.open("rb") as fp:
        for i in range(batches):
            line = fp.readline(MAX_LINE + 1)
            require(0 < len(line) <= MAX_LINE, "missing or oversized batch")
            item = decode(line)
            require(canonical(item) + b"\n" == line and set(item) == {"number", "stage_ms", "assigned_ns", "ended_ns", "rows"}
                    and type(item["number"]) is int and item["number"] == i, "wrong batch record or order")
            yield item, line
        require(not fp.read(1), "extra batch record")


def distribution(values):
    ordered = sorted(values)
    n = len(ordered)
    return dict(n=n, mean=math.fsum(ordered)/n, p50=ordered[(n-1)//2], p95=ordered[(95*n-1)//100],
                p99=ordered[(99*n-1)//100], maximum=ordered[-1])


def summarize(groups):
    return {width: {k: distribution(values) for k, values in metrics.items()}
            for width, metrics in groups.items()}


def verify(root, plan, final, events, clock_ns, stop_ns, *, reference=None):
    """Reconstruct membership, exact FIFO positions, clocks, stage totals and greedy work.

    An accepted diagnostic has a server trace and one matching marker per
    assigned HTTP response. A rejected or expired request has neither.
    """
    request = plan["batch_trace"]
    spec, receipt = final["execution_plan"], final["batch_trace"]
    counts = final["counts"]
    batches, rows = counts["batches"], final["calls"]
    require(type(batches) is type(rows) is int and 0 < batches <= rows <= len(events) <= MAX_ROWS
            and type(clock_ns) is type(stop_ns) is int and 0 < final["ready_ns"] <= clock_ns < stop_ns <= final["exit_ns"]
            and spec["batch_trace"] == VERSION and plan["diagnostic_only"] is True
            and type(request) is dict and set(request) == {"version", "max_rows", "session_sha256"}
            and request["version"] == VERSION and request["max_rows"] == MAX_ROWS
            and type(request["max_rows"]) is int and HEX.fullmatch(request["session_sha256"]),
            "different diagnostic or epoch")
    expected = None
    if reference is not None:
        with (reference / "outputs/000.jsonl").open("rb") as baseline:
            expected = [len(decode(raw)["tokens"]) for raw in baseline]
    owner_pin = hashlib.sha256()
    work = DecoderWork(spec) if "eos_interval" in spec else None
    previous_end = submitted = final["ready_ns"]
    seen = bytearray(len(events))
    widths, totals = Counter(), Counter()
    metrics = defaultdict(lambda: defaultdict(list))
    by_row, pairs = {}, Counter()
    paired = plan["arrival_pattern"] != "independent"
    for batch, line in lines(root / NAME, batches):
        owner_pin.update(line)
        assigned, ended = batch["assigned_ns"], batch["ended_ns"]
        jobs, stages = batch["rows"], batch["stage_ms"]
        require(type(assigned) is type(ended) is int and previous_end <= assigned < ended <= stop_ns
                and type(jobs) is list and 1 <= len(jobs) <= final["batch_size"]
                and all(type(j) is list and len(j) == 4 and all(type(v) is int for v in j) for j in jobs),
                "invalid assignment or physical width")
        previous_end = ended
        width, number = len(jobs), batch["number"]
        key = str(width)
        widths[key] += 1
        duration = (ended-assigned)/1e6
        # Five independently rounded 1 us intervals describe one unrounded host timer.
        require(type(stages) is dict and set(stages) == set(STAGES)
                and all(type(v) is float and 0 <= v < math.inf for v in stages.values())
                and abs(math.fsum(stages[k] for k in STAGES[:-1]) - stages["batch_ms"]) <= .003
                and stages["batch_ms"] <= duration + .00001, "impossible batch stage timing")
        totals.update(stages)
        for k, value in dict(stages, backend_ms=duration, outside_batch_ms=max(0., duration-stages["batch_ms"])).items():
            metrics[key][k].append(value)
        pin = identity([number, assigned, ended, [stages[k] for k in STAGES], [r[:2] for r in jobs]])
        group = by_row.setdefault(key, dict(batches=0, changed_by_row=[0]*width,
                                            missed_by_row=[0]*width, undelivered_by_row=[0]*width))
        group["batches"] += 1
        earlier, outputs = {}, []
        for j, (slot, start, status, generated) in enumerate(jobs):
            require(0 <= slot < len(events) and not seen[slot] and submitted <= start <= assigned
                    and int(status == 200) <= generated <= spec["max_tokens"] and status in (200, 422), "invalid or repeated batch slot")
            submitted = start
            seen[slot] = 1
            e = events[slot]
            timing = e["timing_ms"]
            delivered = e["error"] is None and status == 200 and e["reused"] is True
            rejected = status == 422 and e["reused"] is True and e["failure_verified"] is True
            require(e["status"] == status and (delivered or rejected or closed_reply(e))
                    and identity(e["batch_position"]) == identity([number, j, width, pin, generated])
                    and timing["queue"] == (assigned-start)/1e6 and timing["backend"] == duration
                    and e["sent_ms"]*1e6 - 2 <= start-clock_ns <= ended-clock_ns <= e["end_ms"]*1e6 + 2,
                    "client position, submission or backend timing differs")
            if expected is not None and delivered and not e["changed"]:
                require(generated == expected[e["index"]], "same reply but different output length")
            if work is not None:
                outputs.append(dict(tokens=[None]*generated, eos=status == 200))
            group["changed_by_row"][j] += int(e.get("changed") is True)
            group["missed_by_row"][j] += int(not e["kept_pace"])
            group["undelivered_by_row"][j] += int(not delivered)
            if paired and delivered:
                if e["pair"] in earlier:
                    changed = earlier[e["pair"]]
                    pairs["both" if changed and e["changed"] else "earlier" if changed
                          else "later" if e["changed"] else "neither"] += 1
                earlier[e["pair"]] = e["changed"]
        if work is not None:
            # replay() sorts rows only for offline batching. This call contains just one physical batch.
            work.replay([dict(r, samples=1) for r in outputs])
    actual = dict(request, state="complete", sha256=owner_pin.hexdigest(), batches=batches, rows=rows)
    require(identity(receipt) == identity(actual) and sum(seen) == rows
            and identity(widths) == identity(final["physical_widths"]) and identity(totals) == identity(final["stage_ms"])
            and all(bool(done) == (e["status"] in (200, 422)) == ("batch_position" in e)
                    for done, e in zip(seen, events, strict=True)), "incomplete or different batch accounting")
    if work is not None:
        require(identity(work.summary()) == identity(final["decoder_work"]), "different per-batch decoder work")
    order = dict(status="measured", batches=batches, widths=by_row)
    if paired:
        delivered = sum(a["error"] is b["error"] is None for a, b in zip(events[::2], events[1::2], strict=True))
        order.update(same_batch_pairs_changed=dict(pairs), split_pairs=delivered-sum(pairs.values()),
                     incomplete_pairs=len(events)//2-delivered)
    return dict(version=VERSION, sha256=actual["sha256"], assigned=rows, unassigned=len(events)-rows,
                batches=batches, decoder_work_checked=work is not None, physical_order=order,
                stage_ms_by_width=summarize(metrics))
