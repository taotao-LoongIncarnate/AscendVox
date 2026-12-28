"""One eager backend shared by loopback listeners, with bounded batching and FIFO by default."""
from collections import Counter, deque
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass
import os
import signal
import threading

from core.scheduler import reserve_advanced, take_ready, wait_for_fill
from models.whisper.batches import MAX_ONLINE
from models.whisper.shape import identity, require
from .prefetch import Lookahead, check_counts


# Keep waiting PCM independent from batch width, KV slots and listener slots.
# The default is the original 20 rows. No live resizing or IO during admission.
DEFAULT_QUEUE = 20
MAX_QUEUE = 64


def checked_capacity(capacity):
    require(type(capacity) is int and DEFAULT_QUEUE <= capacity <= MAX_QUEUE,
            "eager queue capacity must be 20..64")
    return capacity


def checked_wait(wait_ms):
    require(type(wait_ms) is int and 0 <= wait_ms <= 20, "eager batch wait must be 0..20 ms")
    return wait_ms


def bind_queue(plan, capacity, wait_ms=None):
    if capacity is None and wait_ms is None:
        return
    require(plan["engine"] == "eager", "queue scheduling requires plain eager")
    if capacity is not None:
        plan["queue_capacity"] = checked_capacity(capacity)
    if wait_ms is not None and checked_wait(wait_ms):
        plan["batch_wait_ms"] = wait_ms
    plan["graph_key"] = identity({k: v for k, v in plan.items() if k != "graph_key"})


def verify_queue(evidence):
    """Check scheduling at both publication and shutdown against the bound plan."""
    expected = checked_capacity(evidence["execution_plan"].get("queue_capacity", DEFAULT_QUEUE))
    wait = checked_wait(evidence["execution_plan"].get("batch_wait_ms", 0))
    require(checked_capacity(evidence["queue_capacity"]) == expected
            and checked_wait(evidence["batch_wait_ms"]) == wait
            and type(evidence["queue_timeout_ms"]) is int and evidence["queue_timeout_ms"] == 30000,
            "eager scheduling does not match the registered plan")
    if "exit_ns" in evidence:
        counts = evidence["counts"]
        held, calls, ns = (counts.get(k, 0) for k in ("fill_attempts", "fill_waits", "fill_ns"))
        require(all(type(v) is int and v >= 0 for v in (held, calls, ns))
                and (not any((held, calls, ns)) or
                     (wait and evidence["batch_size"] > 1 and 0 < held <= calls
                      and held <= counts.get("accepted", 0)
                      and 0 < ns <= evidence["exit_ns"] - evidence["ready_ns"])),
                "impossible eager batch waiting counters")
        if "eos_interval" in evidence["execution_plan"]:
            from models.whisper.greedy import check_online
            check_online(evidence)
    return expected


class _Reply(Future):
    """Use the waiting HTTP handler to release stale rows even during a long decode."""

    def __init__(self, owner, deadline):
        super().__init__()
        self.owner, self.deadline = owner, deadline
        self.set_running_or_notify_cancel()

    def result(self, timeout=None):
        # Explicit timeouts remain local waits. serve142 uses result() and
        # must not time out an assigned row, even if decode takes minutes.
        owner = self.owner
        if timeout is not None or owner is None:
            return super().result(timeout)
        while True:
            left = self.deadline - owner.web.now()
            if left <= 0:
                with owner.gate:
                    owner._expire(owner.web.now())
                return super().result()
            try:
                return super().result(left / 1e9)
            except TimeoutError:
                if self.done():
                    return super().result()


@dataclass(repr=False)
class _Job:
    id: str
    pcm: bytes
    lang: str
    start: int
    deadline: int
    reply: _Reply
    priority: bool = False
    deferred: bool = False


class Owner:
    """Keep serve142's per-row protocol, including 422 and queue-only timeouts."""

    lane = "shared"

    def __init__(self, web, languages, stop_file, *, batch_size=1, queue_capacity=DEFAULT_QUEUE, wait_ms=0):
        self.cfg = dict(mode="eager", languages=languages, max_samples=480000,
                        queue_capacity=checked_capacity(queue_capacity), max_connections=64,
                        queue_timeout_ms=30000, idle_timeout_s=120)
        if type(batch_size) is not int or not 1 <= batch_size <= MAX_ONLINE:
            raise ValueError("invalid eager batch size")
        self.batch_size = batch_size
        self.wait_ms = checked_wait(wait_ms)
        self.web = web
        self.stop_file = stop_file
        self.lock = threading.RLock()
        self.gate = threading.Condition(self.lock)
        self.closed = threading.Event()
        self.events = Counter()
        self.early = None
        self.preview_boost_ms = 0
        self.queue = deque()
        self.active = {}
        self.accepting = False
        self._requested = False
        self.failed = None
        self.ahead = None

    def start_prefetch(self, backend):
        if self.ahead is not None or self.accepting or self.closed.is_set():
            raise RuntimeError("start CPU preparation once before accepting jobs")
        if not callable(getattr(backend, "transcribe_prepared", None)):
            raise TypeError("selected owner cannot consume prepared features")
        self.ahead = Lookahead(backend.make_cpu_preparer(), self.batch_size, self.events,
                               timeout=self.cfg["queue_timeout_ms"] / 1000)
        self.ahead.start()

    def request_stop(self, *_):
        # Called from signal handlers as well as the owner thread.
        self._requested = True

    @property
    def requested(self):
        # A busy backend may spend a long time between polls. Stop admitting
        # on both listeners as soon as either one observes the marker.
        if not self._requested and self.stop_file.is_file():
            self.request_stop()
        return self._requested

    def stats(self):
        with self.lock:
            return dict(self.events)

    def _expire(self, now):
        # The timeout is fixed across both listeners, so deadlines are FIFO.
        # Hold the admission lock to race safely with model assignment and
        # other handlers. Assigned rows are no longer present in this deque.
        while self.queue and self.queue[0].deadline <= now:
            self._finish(self.queue.popleft(), now, now, 504, "queue_timeout")

    def submit(self, pcm, lang, rid, *, first_preview=False):
        with self.gate:
            if not self.accepting or self.requested:
                return 503, "not_ready"
            if "min_samples" in self.cfg and not self.cfg["min_samples"]*2 <= len(pcm) <= self.cfg["max_samples"]*2:
                return 422, "short_speech_requires_1_to_4_seconds"
            now = self.web.now()
            self._expire(now)
            if rid in self.active:
                self.events["duplicate_active_id"] += 1
                return 409, "duplicate_active_id"
            if len(self.queue) >= self.cfg["queue_capacity"]:
                self.events["rejected_full"] += 1
                return 429, "queue_full"
            deadline = now + self.cfg["queue_timeout_ms"] * 1_000_000
            if first_preview:
                if not self.preview_boost_ms:
                    return 400, "preview_priority_disabled"
                self.events["first_previews"] += 1
            job = _Job(rid, pcm, lang, now, deadline, _Reply(self, deadline), first_preview)
            self.active[rid] = job
            self.queue.append(job)
            self.events["accepted"] += 1
            self.events["peak_queue"] = max(self.events["peak_queue"], len(self.queue))
            if self.ahead is not None:
                self.ahead.offer(self.queue)
            self.gate.notify()
            return 0, job.reply

    def _finish(self, job, assigned, ended, code, reason, value=None):
        # Caller holds the admission lock. Only the device owner settles
        # assigned jobs. A handler may release an expired, unassigned row.
        if code == 504 and self.ahead is not None:
            self.ahead.expire(job)
        del self.active[job.id]
        self.events[str(code)] += 1
        job.reply.owner = None
        job.reply.set_result((code, reason, value or {}, job.start, assigned, ended))

    def close(self):
        """Release pending HTTP handlers before joining any listener threads."""
        with self.gate:
            self.accepting = False
            self.request_stop()
            self.closed.set()
            self.queue.clear()
            if self.active:
                self.failed = self.failed or "OwnerStopped"
                now = self.web.now()
                for job in list(self.active.values()):
                    self._finish(job, now, now, 503, "owner_failed")
            self.gate.notify_all()
            ahead, self.ahead = self.ahead, None
        if ahead is not None:
            try:
                ahead.close()
            except Exception as exc:
                self.failed = self.failed or type(exc).__name__

    def close_on_exit(self, exc_type, _value, _traceback):
        # ExitStack runs cleanup before the outer handler sees startup errors.
        # Preserve the real cause when close also needs to release a waiter.
        if exc_type is not None:
            self.failed = self.failed or exc_type.__name__
        self.close()

    def _run_batch(self, backend, jobs, assigned, ticket=None):
        observed = {}
        delivered = set()
        observed_ns = None
        try:
            if ticket is not None:
                # The queue lock was released at normal assignment. Waiting
                # for this exact batch is charged to its backend duration.
                features, duration, hit, wait = ticket.wait()
                with self.gate:
                    self.ahead.consume(ticket, duration, hit, wait)
                    self.ahead.offer(self.queue)
                rows = backend.transcribe_prepared([(job.pcm, job.lang) for job in jobs], features)
            elif self.batch_size == 1:
                rows = [backend.transcribe(jobs[0].pcm, jobs[0].lang)]
            else:
                payload = [(job.pcm, job.lang) for job in jobs]
                # Age is measured before this physical batch. Never inspect audio to guess its role.
                eligible = tuple(i for i,j in enumerate(jobs) if assigned-j.start >= 40_000_000) if (
                    self.early and len(jobs)>1) else ()
                if not eligible:
                    rows = backend.transcribe_batch(payload)
                else:
                    def consume(found):
                        nonlocal observed_ns
                        require(observed_ns is None and set(found) <= set(eligible), "bad early row positions")
                        for i,raw in found.items():
                            row=self.web.checked(raw)
                            require(row["eos"] and row["tokens"] and row["text"], "incomplete early row")
                            observed[i]=row
                        with self.gate:
                            observed_ns = self.web.now()
                            self.events["early_checks"] += 1
                            self.events["early_found"] += len(observed)
                            if self.early=="dispatch":
                                for i,value in observed.items():
                                    job=jobs[i]
                                    require(self.active.get(job.id) is job and not job.reply.done(),
                                            "early row no longer owned")
                                    # Keep the verification snapshot private once the Future is observable.
                                    reply=dict(value,tokens=value["tokens"].copy())
                                    self._finish(job,assigned,observed_ns,200,None,reply)
                                    delivered.add(i)
                                    self.events["early_sent"] += 1
                    with self.gate:
                        self.events["early_batches"] += 1
                        self.events["early_candidates"] += len(eligible)
                    rows = backend.observed_batch(payload,eligible,consume)
            if type(rows) is not list or len(rows) != len(jobs):
                raise ValueError("eager batch result size mismatch")
            # The default path publishes only after full validation. With dispatch the
            # early EOS rows were final and have already been type-checked and delivered.
            values = [self.web.checked(row) for row in rows]
            if observed and any(values[i]!=value for i,value in observed.items()):
                raise ValueError("intermediate EOS differs from final output")
        except BaseException as exc:
            ended = self.web.now()
            with self.gate:
                self.failed = type(exc).__name__
                self.accepting = False
                self.request_stop()
                for i, job in enumerate(jobs):
                    if i not in delivered and self.active.get(job.id) is job:
                        self._finish(job, assigned, ended, 500, "backend_failure")
                self.close()
            if not isinstance(exc, Exception):
                raise
            return
        ended = self.web.now()
        with self.gate:
            if self.ahead is not None:
                self.ahead.active = False
            if observed:
                self.events["early_verified"] += len(observed)
                self.events["early_lead_ns"] += (ended-observed_ns)*len(observed)
            for index,(job,value) in enumerate(zip(jobs, values)):
                if index in delivered:
                    continue
                code, reason = (200, None) if value["eos"] else (422, "no_eos")
                self._finish(job, assigned, ended, code, reason, value)

    def work(self, backend):
        """Single owner. Only a positive explicit budget can delay assignment."""
        while True:
            with self.gate:
                if self.ahead is not None:
                    try:
                        self.ahead.reap()
                    except BaseException as exc:
                        self.failed = self.failed or type(exc).__name__
                        self.close()
                        raise
                if self.requested:
                    self.accepting = False
                    if not self.queue:
                        return
                if not self.queue:
                    self.gate.wait(.05)
                    continue
                if self.wait_ms and len(self.queue) < self.batch_size and not self._requested:
                    begin = self.web.now()
                    waits = wait_for_fill(self.queue, self.gate, self.closed, self.batch_size,
                                          self.wait_ms * 1_000_000, self.web.now,
                                          ticks_per_second=1_000_000_000, draining=lambda: self.requested)
                    if waits:
                        self.events["fill_attempts"] += 1
                        self.events["fill_waits"] += waits
                        self.events["fill_ns"] += self.web.now() - begin
                    if self.closed.is_set():
                        return
                    if not self.queue:
                        continue
                # Use the actual assignment instant for all rows, after any
                # optional wait. An expired job must not start decoding.
                assigned = self.web.now()
                if self.preview_boost_ms and len(self.queue) > self.batch_size:
                    self._expire(assigned)
                    jobs, moved = reserve_advanced(self.queue, self.batch_size,
                                                   self.preview_boost_ms * 1_000_000)
                    self.events["first_promotions"] += moved
                else:
                    jobs = take_ready(self.queue, self.gate, self.closed, self.batch_size, 0,
                                      lambda: assigned,
                                      lambda job: self._finish(job, assigned, assigned, 504, "queue_timeout"))
                ticket = self.ahead.claim(jobs) if self.ahead is not None else None
                if not jobs:
                    continue
                if self.ahead is not None:
                    self.ahead.active = True
                    self.ahead.offer(self.queue)
                self.events["batches"] += 1
                self.events["batch_%d" % len(jobs)] += 1
                self.events["backend_rows"] += len(jobs)
            self._run_batch(backend, jobs, assigned, ticket)
            del jobs, ticket  # Don't retain PCM while waiting for new work.

    def clean(self):
        with self.lock:
            finished = sum(self.events[str(code)] for code in (200, 422, 500, 503, 504))
            return (not self.failed and not self.queue and not self.active
                    and self.events["accepted"] == finished)

    def verify_backend(self, backend):
        """After all listeners join, reconcile the model's independent receipts."""
        if self.failed:
            return
        counts = {n: self.events[f"batch_{n}"] for n in range(1, self.batch_size + 1)
                  if self.events[f"batch_{n}"]}
        if self.early:
            c=self.events
            if not (c["early_sent"]==(c["early_verified"] if self.early=="dispatch" else 0)
                    and c["early_found"]==c["early_verified"]<=c["200"]
                    and c["early_found"]<=c["early_candidates"]<=backend.calls
                    and c["early_checks"]<=c["early_batches"]<=c["batches"]):
                self.failed = "EarlyEosAccountingMismatch"
        if (backend.calls != self.events["200"] + self.events["422"]
                or getattr(backend, "widths", counts) != counts):
            self.failed = "BackendAccountingMismatch"
        try:
            check_counts(self.events, getattr(backend, "eager_frontend", "full").endswith("prefetch"),
                         self.batch_size, getattr(backend, "prepared_rows", 0))
        except ValueError:
            self.failed = self.failed or "FeatureAccountingMismatch"


def _close_listener(listener, thread):
    if thread.ident is None:
        listener.server_close()
    else:
        listener.drain()
        thread.join()


def _freeze_for_service(stack, meta):
    """Keep the prewarmed model out of later full-heap scans in a dedicated worker."""
    import gc
    from time import monotonic_ns

    # Only a fresh, dedicated main-thread owner can safely undo its own freeze.
    if threading.current_thread() is not threading.main_thread():
        meta["startup_gc"] = {"state": "non_main_thread"}
    elif not gc.isenabled():
        meta["startup_gc"] = {"state": "already_disabled"}
    elif gc.get_freeze_count():
        meta["startup_gc"] = {"state": "already_frozen"}
    else:
        started = monotonic_ns()
        collected = gc.collect(2)
        gc.freeze()
        stack.callback(gc.unfreeze)
        meta["startup_gc"] = dict(state="frozen", objects=gc.get_freeze_count(),
                                  collected=collected, elapsed_ns=monotonic_ns() - started)


def online(web, ctx, owner, ports, start, *, batch_size=1):
    """Bind all ports before accepting work. Drain all handlers before exit.json."""
    owner_type = Owner
    if "batch_trace" in ctx.plan:
        from .batch_trace import VERSION, TracedOwner
        require(ctx.plan["batch_trace"] == VERSION, "unsupported batch diagnostic")
        owner_type = TracedOwner
    server = owner_type(web, ctx.plan["languages"], ctx.run / "STOP", batch_size=batch_size,
                        queue_capacity=ctx.plan.get("queue_capacity", DEFAULT_QUEUE),
                        wait_ms=ctx.plan.get("batch_wait_ms", 0))
    # Use the same verified identity as serve275's joint owners.
    server.cfg["options"] = {"model": ctx.key}
    if "preview_boost_ms" in ctx.plan:
        boost = ctx.plan["preview_boost_ms"]
        require(type(boost) is int and 1 <= boost <= 24 and batch_size > 1
                and "short_window" in ctx.plan and "batch_trace" not in ctx.plan
                and ctx.plan.get("eager_frontend") == "npu-dft", "unexpected preview priority")
        server.preview_boost_ms = boost
    if "early_eos" in ctx.plan:
        require(ctx.plan["early_eos"] in ("shadow","dispatch") and "short_window" in ctx.plan
                and "online_warmup" in ctx.plan and "batch_trace" not in ctx.plan and batch_size>1
                and ctx.plan.get("eos_interval") in (2,4) and ctx.plan.get("eager_frontend")=="npu-dft",
                "unexpected early EOS execution mode")
        server.early=ctx.plan["early_eos"]
    if "short_window" in ctx.plan:
        from models.whisper.short_window import MIN_SAMPLES, MAX_SAMPLES
        server.cfg.update(min_samples=MIN_SAMPLES, max_samples=MAX_SAMPLES)
    meta = dict(**ctx.evidence(), pid=os.getpid(), mode="eager", languages=server.cfg["languages"],
                start_ns=start,
                first_word642=False, protocol="POST /v1/transcribe", stopped_cleanly=False,
                batch_size=batch_size, batch_wait_ms=server.wait_ms, queue_capacity=server.cfg["queue_capacity"],
                queue_timeout_ms=server.cfg["queue_timeout_ms"])
    # Direct's two short-window workers leave four extra connection slots
    # per listener for control traffic. No extra queue entries or model slots.
    connections = os.environ.get("ASCENDVOX_DUAL_SHORT_CONNECTIONS")
    extended = connections in ("288", "320", "384", "448", "512")
    if extended or connections in ("128", "192", "256"):
        require("short_window" in ctx.plan, "wider listeners require short-window service")
        server.cfg["max_connections"] = int(connections) + 4
        meta["wide_listener_limit"] = server.cfg["max_connections"]
    if extended:
        from .wide import descriptors, Listeners
        meta["listener_transport"] = "asyncio-http-v1"
    try:
        if len(ports) != 2:
            raise ValueError("eager online requires two ports")
        if ctx.plan.get("batch_size", batch_size) != batch_size:
            raise ValueError("batch size differs from execution plan")
        if ctx.plan.get("eager_frontend", "full") != getattr(owner, "eager_frontend", "full"):
            raise ValueError("CPU frontend differs from execution plan")
        if batch_size > 1 and not callable(getattr(owner, "transcribe_batch", None)):
            raise TypeError("selected eager backend does not implement batching")
        with ExitStack() as stack:
            if threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGINT, signal.SIGTERM):
                    previous = signal.signal(sig, server.request_stop)
                    stack.callback(signal.signal, sig, previous)
            if "online_warmup" in ctx.plan:
                from .warmup import verify
                meta["warmup"] = owner.warmup(lambda: server.requested, web.now)
                verify(dict(meta, ready_ns=web.now()))
                if server.requested:
                    raise RuntimeError("startup cancelled after online warmup")
                if extended or connections in ("192", "256"):
                    _freeze_for_service(stack, meta)
            if extended:
                descriptors(int(connections))
                group = Listeners(web, server, ports)
                endpoints = [group]
            else:
                endpoints = (web.HTTP(server, port) for port in ports)
            listeners = []
            for listener in endpoints:
                thread = threading.Thread(target=listener.serve_forever, args=(.05,))
                stack.callback(_close_listener, listener, thread)
                listeners.append((listener, thread))
            stack.push(server.close_on_exit)
            if ctx.plan.get("eager_frontend", "full").endswith("prefetch"):
                server.start_prefetch(owner)
            for _, thread in listeners:
                thread.start()
            server.accepting = True
            ready = web.now()
            sockets = group.items if extended else [s for s, _ in listeners]
            meta.update(ports=[s.server_port for s in sockets], ready_ns=ready, ready_ms=(ready - start) / 1e6)
            web.save(ctx.run / "ready.json", meta)
            print("ASR_READY", meta["ports"], ctx.key, flush=True)
            server.work(owner)
        if extended:
            meta["peak_connections"] = [s.peak_connections for s in sockets]
        server.verify_backend(owner)
        meta["stopped_cleanly"] = server.clean()
        return int(not meta["stopped_cleanly"])
    except BaseException as exc:
        server.failed = server.failed or type(exc).__name__
        raise
    finally:
        if hasattr(owner, "widths"):
            meta["physical_widths"] = dict(owner.widths)
        if hasattr(owner, "stage_ms"):
            meta["stage_ms"] = dict(owner.stage_ms)
        if getattr(owner,"encoder_work",None) is not None:
            meta["encoder_work"] = owner.encoder_work.evidence()
        if getattr(owner,"decoder_work",None) is not None:
            meta["decoder_work"] = owner.decoder_work.summary()
        if getattr(owner,"fixed_decoder",None) is not None:
            meta["fixed_decoder"] = owner.fixed_decoder.evidence()
        if hasattr(owner, "frontend_evidence"):
            meta["frontend"] = owner.frontend_evidence()
        if "batch_trace" in ctx.plan:
            meta["batch_trace"] = server.receipt(ctx.run)
        web.save(ctx.run / "exit.json", dict(meta, calls=owner.calls, counts=server.stats(),
                                             failure=server.failed, exit_ns=web.now()))
