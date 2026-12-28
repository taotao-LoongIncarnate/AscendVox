"""Local replay drivers. Identical per-lane order, arrival clock and reply checks."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextlib
import http.client as http
import io
import re
import threading
import time


HOST = "127.0.0.1"
ENDPOINT = "/v1/transcribe"
MAX_RESPONSE = 1 << 20
# A paired lane can leave either HTTP reader idle for the whole recording.
# Stagger both arms on the same clock, well inside the 120 s idle limit.
_PAIR_INTERVAL = 45.
_AUDIO_GUARD = .25
FAILURES = (OSError, http.HTTPException, EOFError, ValueError, asyncio.LimitOverrunError)


def _bounded(response):
    # Both local services use a single fixed Content-Length. Never wait on a
    # missing frame boundary or parse the next reply as part of this one.
    if (response.headers.get_all("Transfer-Encoding")
            or len(response.headers.get_all("Content-Length",[]))!=1
            or response.length is None or not 0<=response.length<=MAX_RESPONSE):
        raise ValueError("need a bounded fixed-length response")


def drive(lanes, verify, prepare, clock, driver, *, dispatch=None, epoch=None):
    """lanes contain (port, [(relative due seconds, index), ...]) pairs.

    verify checks a real persistent HTTPConnection before the start. prepare
    runs when audio is due and returns body, headers and a completion callback.
    Both drivers retain errors, count late sends and never retry an event.
    """
    if dispatch is not None and driver!="threads":
        raise ValueError("connection selection requires the threaded driver")
    if driver=="threads":
        _threaded(lanes, verify, prepare, clock, dispatch=dispatch, epoch=epoch)
    elif driver in ("asyncio", "asyncio-port"):
        asyncio.run(_asynchronous(lanes, verify, prepare, clock, epoch=epoch, port_driver=driver=="asyncio-port"))
    else:
        raise ValueError("unknown replay driver")


def _threaded(lanes, verify, prepare, clock, *, dispatch=None, epoch=None):
    start = 0.

    def ready():
        nonlocal start
        start = (clock() if epoch is None else epoch())+.5

    barrier = threading.Barrier(len(lanes)+1, action=ready, timeout=90)

    def wait_until(due):
        while (remaining := due-(clock()-start))>0:
            time.sleep(remaining)

    def worker(lane, port, work):
        try:
            with contextlib.ExitStack() as stack:
                connections = []
                ports = port if dispatch is not None else (port,)
                for target in ports:
                    conn = stack.enter_context(contextlib.closing(http.HTTPConnection(HOST, target, timeout=30)))
                    verify(conn)
                    if conn.sock is None:
                        raise ValueError("expected a persistent verification connection")
                    if dispatch is not None:
                        conn.auto_open = False
                    connections.append((conn,conn.sock))
                barrier.wait()
                tick = _PAIR_INTERVAL * (1 + lane / len(lanes)) / 2
                for due, index in work:
                    # The lane thread alone owns these sockets. Recheck both
                    # peers between requests, independently of all decisions.
                    # Never shift due times or hide the cost of a slow check.
                    while dispatch is not None and tick + _AUDIO_GUARD <= due:
                        wait_until(tick)
                        for conn, original in connections:
                            if conn.sock is not original:
                                raise ValueError("lost paired connection before health check")
                            verify(conn)
                            if conn.sock is not original:
                                raise ValueError("lost paired connection during health check")
                        tick += _PAIR_INTERVAL
                    wait_until(due)
                    audio, headers, complete = prepare(index)
                    if dispatch is None:
                        conn, original = connections[0]
                        sent = clock()-start
                    else:
                        peer, sent = dispatch(index, start, clock)
                        if type(peer) is not int or not 0<=peer<len(connections):
                            raise ValueError("invalid connection selection")
                        conn, original = connections[peer]
                    try:
                        conn.request("POST", ENDPOINT, body=audio, headers=headers)
                        with conn.getresponse() as response:
                            _bounded(response)
                            raw = response.read()
                            error = None if response.status==200 else "http_"+str(response.status)
                    except FAILURES as exc:
                        raw, error = None, type(exc).__name__
                    reused = original is not None and conn.sock is original
                    if not complete(start, sent, raw, error, reused):
                        conn.close()
        except BaseException:
            barrier.abort()
            raise

    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        futures = []
        try:
            for lane,(port,work) in enumerate(lanes):
                futures.append(pool.submit(worker,lane,port,work))
            barrier.wait()
        except BaseException:
            barrier.abort()
            for future in futures:
                with contextlib.suppress(threading.BrokenBarrierError):
                    future.result()
            raise
        for future in futures:
            future.result()


class _Request(http.HTTPConnection):
    """Use the standard library's header encoder and field validation on both arms."""
    def __init__(self, port, audio, headers):
        super().__init__(HOST,port)
        self.parts = []
        self.request("POST",ENDPOINT,body=audio,headers=headers)

    def send(self, data):
        self.parts.append(data)


class _Header:
    def __init__(self, data):
        self.data = data

    def makefile(self, mode):
        return io.BytesIO(self.data)


_FIXED_OK = re.compile(
    rb"HTTP/1.1 200 OK\r\nServer: ASR \r\nDate: [A-Za-z0-9 :,]{29}\r\n"
    rb"Content-Type: application/json; charset=utf-8\r\nContent-Length: ([1-9][0-9]{0,6})\r\n"
    rb"Cache-Control: no-store\r\n\r\n")


async def _read(reader, *, port_driver=False):
    head = await reader.readuntil(b"\r\n\r\n")
    # Fast path only for an exact, single-length keepalive frame. Every other
    # response still needs the full HTTP parser and the same body verifier.
    if port_driver and (match := _FIXED_OK.fullmatch(head)):
        size = int(match[1])
        if size > MAX_RESPONSE:
            raise ValueError("oversize response")
        return 200, await reader.readexactly(size), False
    with http.HTTPResponse(_Header(head)) as response:
        response.begin()
        _bounded(response)
        data = await reader.readexactly(response.length)
        return response.status, data, response.will_close


async def _asynchronous(lanes, verify, prepare, clock, *, epoch=None, port_driver=False):
    async def open_verified(port):
        # Only setup uses the bounded thread pool. Transfer the exact verified
        # socket to the event loop, retaining the initial connection identity.
        with contextlib.closing(http.HTTPConnection(HOST, port, timeout=30)) as conn:
            await asyncio.to_thread(verify,conn)
            if conn.sock is None:
                raise ValueError("expected a persistent verification connection")
            pair = await asyncio.open_connection(sock=conn.sock)
            conn.sock = None
            return pair

    async def worker(port, work, pair):
        reader, writer = pair
        original = writer
        try:
            for due,index in work:
                while (remaining := due-(clock()-start))>0:
                    await asyncio.sleep(remaining)
                audio, headers, complete = prepare(index)
                sent = clock()-start
                try:
                    async with asyncio.timeout(30):
                        if writer is None:
                            reader,writer = await asyncio.open_connection(HOST,port)
                        writer.writelines(_Request(port,audio,headers).parts)
                        await writer.drain()
                        status,raw,closing = await _read(reader, port_driver=port_driver)
                        error = None if status==200 else "http_"+str(status)
                except FAILURES as exc:
                    raw, error, closing = None, type(exc).__name__, True
                ok = complete(start,sent,raw,error,writer is original and not closing)
                if (not ok or closing) and writer is not None:
                    writer.close()
                    writer = None
        finally:
            if writer is not None:
                writer.close()

    pairs = await asyncio.gather(*(open_verified(port) for port,_ in lanes),return_exceptions=True)
    try:
        for pair in pairs:
            if isinstance(pair,BaseException):
                raise pair
        start = (clock() if epoch is None else epoch())+.5
        await asyncio.gather(*(worker(port,work,pair) for (port,work),pair in zip(lanes,pairs,strict=True)))
    finally:
        for pair in pairs:
            if not isinstance(pair,BaseException):
                pair[1].close()
