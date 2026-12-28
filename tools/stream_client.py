"""Independent local streams for a Direct short-utterance service.

    with StreamClient(tuning_dir) as client:
        with client.open("en") as stream:
            first = stream.feed(pcm[:32000])
            final = stream.feed(pcm[32000:], final=True)

Pass only new mono 16 kHz PCM16LE bytes. Each feed sends the whole prefix.
Use one stream per speaker. The constructor only attaches. Use serve() or
tune() to start and drain a foreground service within the same context.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import threading
import time
from weakref import finalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Load the same token checks as the RC3 SDK, including from an isolated -IBS CLI.
sys.path.insert(0, str(ROOT))
try:
    from models.whisper import draft
    from models.whisper.shape import DECODER_BUDGET, decode, load, require
finally:
    sys.path.pop(0)
SDK = runpy.run_path(str(ROOT/"sdk/ascend.py"))
ShortSession, LiveResult, RecognitionError = (SDK[k] for k in ("ShortSession","LiveResult","RecognitionError"))
selected = runpy.run_path(str(HERE/"reuse_live.py"))["selected"]


@dataclass(frozen=True)
class Receipt(LiveResult):
    """Client latencies use monotonic time. The server supplies timing_ms."""
    port: int
    utterance_id: str
    elapsed_ms: float
    first_ms: float | None
    final_ms: float | None
    visible: bool
    first_visible: bool | None


def _message(conn):
    with conn.getresponse() as response:
        status = response.status
        sizes = response.headers.get_all("Content-Length", [])
        # serve142 refuses excess connections before a handler can send JSON.
        if status == 503 and sizes == ["0"] and response.length == 0:
            raise RecognitionError("connection limit",status=status,partial={"error":"connection_limit"})
        if (response.version != 11 or response.headers.get_all("Transfer-Encoding") or len(sizes) != 1
                or not re.fullmatch("[0-9]{1,7}",sizes[0]) or response.length != int(sizes[0])
                or not 0 < response.length <= 4 << 20):
            raise RecognitionError("invalid HTTP framing or size",status=status)
        size = response.length
        raw = response.read(size)
    try:
        data = decode(raw)
        require(len(raw) == size and isinstance(data,dict), "invalid response")
    except (ValueError,RecursionError,OverflowError) as exc:
        raise RecognitionError("invalid JSON response",status=status) from exc
    if status != 200:
        raise RecognitionError("service rejected request",status=status,partial=data)
    return data


class _Stream(ShortSession):
    """One keep-alive connection. Never reroute an utterance or replay a lost request."""
    def __init__(self, manager, port, language):
        self.manager = manager
        super().__init__(port,language,timeout=manager.timeout,
                         use_draft=manager.native,expected_id=manager.model_id)

    @staticmethod
    def _model_name(value):
        return isinstance(value,str) and re.fullmatch("(wsp|lv3)-[a-f0-9]{64}",value) is not None

    @property
    def port(self):
        return self._port

    def _connect(self):
        with self._gate:
            if self._closed:
                raise RuntimeError("stream is closed")
            self._client.request("GET","/readyz" if self.manager.native else "/healthz")
            info = _message(self._client)
            if self._client.sock is None:
                raise RecognitionError("listener closed the connection during handshake")
            self._client.auto_open = False
            self.owner = self.manager._bind(self.port,info)

    def _response(self,rid,pcm,final,draft,run):
        if self.manager.native:
            return super()._response(rid,pcm,final,draft,run)
        # The general eager handler transcribes each prefix independently. It
        # echoes model_id when X-Model-Id is sent and has no draft or final echo.
        row = _message(self._client)
        text, tokens, timing = row.get("text"), row.get("tokens"), row.get("timing_ms")
        if not (row.get("model_id")==self.model_id and row.get("mode")=="eager"
                and row.get("request_id")==rid and row.get("language")==self._lang
                and row.get("pcm_sha256")==hashlib.sha256(pcm).hexdigest()):
            raise RecognitionError("unexpected model, request or PCM identity",status=200)
        if not (row.get("ok") is True and row.get("eos") is True and row.get("error",True) is None
                and isinstance(text,str) and (text.strip() or not final)
                and isinstance(tokens,list) and (tokens or not text.strip())
                and len(tokens)<=self.manager.budget
                and all(type(t) is int and 0<=t<self.manager.vocab for t in tokens)
                and isinstance(timing,dict) and all(type(timing.get(k)) in (int,float)
                    and math.isfinite(timing[k]) and timing[k]>=0 for k in ("queue","backend","server"))):
            raise RecognitionError("incomplete general response",status=200,partial=row)
        return LiveResult(rid,self._lang,text,tuple(tokens),final,len(pcm)//2,timing),self.model_id,None

    def feed(self,pcm16le,*,final=False,captured_ns=None):
        """Send an increment and wait for its receipt. A failed stream is closed.

        captured_ns may be the monotonic_ns() time of the last sample. If
        omitted, elapsed_ms starts at entry to this call, before any lock wait.
        """
        entered = time.monotonic_ns()
        stamp = entered if captured_ns is None else captured_ns
        with self._gate:
            if self._closed or self.manager.closed:
                raise RuntimeError("stream is closed")
            try:
                require(type(stamp) is int and 0 < stamp <= entered, "invalid monotonic capture time")
                if not self.manager.native and len(self._pcm)+memoryview(pcm16le).nbytes < 32000:
                    raise ValueError("general short prefix must reach one second before the first feed")
                first = not self._pcm
                if self.manager.native and first:
                    self._run_id = self.owner
                result = super().feed(pcm16le,final=final)
                elapsed = (time.monotonic_ns()-stamp)/1e6
                visible = bool(result.text.strip())
                if first:
                    self._utterance = result.request_id
                    self._first_ms = None if final else elapsed
                    self._first_visible = None if final else visible
                if self._client.sock is None:
                    self.close()
                return Receipt(**vars(result), port=self.port, utterance_id=self._utterance,
                               elapsed_ms=elapsed, first_ms=self._first_ms,
                               final_ms=elapsed if final else None, visible=visible, first_visible=self._first_visible)
            except BaseException:
                self.close()
                raise

    def close(self):
        # Unlike reset(), a normal close lets an accepted call finish.
        with self._gate:
            if not self._closed:
                try:
                    super().close()
                finally:
                    self.manager._release(self)


def native_owner(root, report):
    """Read only services launched from this selection. Do not scan ports or tuning trials."""
    ready = []
    for path in (root/"native").glob("serve.*/run/status.json"):
        if (path.parent/"service/exit.json").exists():
            continue
        status = load(path)
        if (status.get("stage")=="ready" and status.get("ready") is True
                and status.get("model_id")==report["model_id"]
                and status.get("variant")==report["selection"]["variant"]
                and status.get("run_id")):
            ready.append((status["ports"],status["run_id"]))
    require(len(ready)==1, "start the selected native service or specify its ready --ports in order")
    return ready[0]


def _stop(proc, owner):
    if os.getpid() != owner:  # A forked client does not own the foreground process.
        return
    proc.terminate()  # The launcher verifies its own run before draining.
    output, _ = proc.communicate()
    return proc.returncode, output


def _event(raw):
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    raise RuntimeError("missing or invalid foreground service receipt")


class StreamClient:
    """Thread-safe pool of independent streams over local ports.

    open() checks a persistent connection on the least populated port, rotating
    ties. close() waits for in-flight calls, closes these client sockets and
    drains a service only when this client launched it.
    """
    def __init__(self,tuning_dir,ports=None,*,timeout=30.):
        root = Path(tuning_dir).expanduser().resolve(strict=True)
        report,command = selected(root,preview=True)
        self.tuning_dir = root
        self.model_id = report["model_id"]
        self.native = report["route"]=="native"
        self.variant = report["selection"]["variant"]
        self.direct_mode = command[2]
        self._owners = {}
        if ports is None and self.native:
            ports,self._owners[None] = native_owner(root,report)
        elif ports is None:
            reply = subprocess.run(command[:3]+["status"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
            require(reply.returncode == 0, "could not query service status")
            status = json.loads(reply.stdout)
            require(status.get("model_id") == self.model_id and status.get("ports"),
                    "start the selected Direct service before opening streams")
            ports = status["ports"]
        self.ports = tuple(ports)
        expected = 2 if self.native else 2*report["selection"]["config"]["workers"]
        require(expected in (2,4) and len(self.ports)==expected and all(type(p) is int and 1<=p<=65535 for p in self.ports)
                and len(set(self.ports))==expected, f"provide {expected} distinct loopback ports")
        card = load(Path(report["registered"])/"model.json")
        require(card["model_id"]==self.model_id,"different registered model")
        spec = card["spec"]
        self.languages = tuple(spec["prompts"])
        self.language = self.languages[0] if len(self.languages)==1 else None
        self.vocab = spec["vocab"]
        self.budget = min(DECODER_BUDGET,spec["geometry"]["max_target_positions"]
                          - max(map(len,spec["prompts"].values())))
        self.timeout = timeout
        self.closed = False
        # Direct announces two adjacent listeners per worker. Keep that public
        # order, and rotate only the tie-breaker so independent clients opening
        # one stream do not all attach to the same process or listener.
        self._order = deque(self.ports)
        if expected == 4:
            a,b,c,d = self.ports
            self._order = deque((a,c,b,d))
            self._order.rotate(-(os.urandom(1)[0] % 4))
            self._peer = {a:b, b:a, c:d, d:c}
        self._lock = threading.Lock()
        self._closing = threading.Lock()
        self._streams = {p:set() for p in self.ports}
        self.owns_service = False
        self._proc = self._finish = self.exit = None

    @classmethod
    def serve(cls, tuning_dir, *, language=None, timeout=30., launcher=None):
        """Start a saved Direct selection. Use with or close() to verify drain."""
        root = Path(tuning_dir).expanduser().resolve(strict=True)
        return cls._launch(root, ["--reuse",root], language, timeout, launcher)

    @classmethod
    def tune(cls, model, samples, *, out, language=None, languages=None, from_long=False, pyav=False,
             metadata=None, adapter=None, ct2_tokenizer=None, expect_tokenizer_sha256=None, model_store=None,
             expect_base_id=None, expect_sha256=None, expect_adapter_id=None, max_wer=None,
             max_wer_rise_pp=None, lanes=None, seconds=None, min_p95_headroom_pct=None,
             route=None, live_graph=None, live_queue=None, native_positions=None, join_short_fit=False,
             native_representatives=False, resume_from=None, timeout=30., launcher=None):
        """Tune live service with local weights, then serve the selected configuration.

        Give a new output directory. language is the default prompt for samples
        and streams. languages restricts a new registration. With the optional
        Tiny.en queue kit, live_queue="auto" permits a measured second queue
        size. Omission retains the ordinary graph choice. Reuse with serve(out).
        """
        root = Path(out).expanduser().resolve()
        args = [model,"--tune",samples,"--out",root]
        for flag, values in (("--languages",languages),("--lanes",lanes)):
            if values is not None:
                if isinstance(values,(str,bytes)) or not (items := tuple(values)):
                    raise ValueError(f"{flag} requires a nonempty sequence")
                args.extend([flag,*map(str,items)])
        for flag, value in (("--language",language),("--metadata",metadata),("--adapter",adapter),("--model-store",model_store),
                            ("--ct2-tokenizer",ct2_tokenizer),("--expect-tokenizer-sha256",expect_tokenizer_sha256),
                            ("--expect-base-id",expect_base_id),("--expect-sha256",expect_sha256),
                            ("--expect-adapter-id",expect_adapter_id),("--max-wer",max_wer),
                            ("--max-wer-rise-pp",max_wer_rise_pp),("--seconds",seconds),
                            ("--min-p95-headroom-pct",min_p95_headroom_pct),("--resume-from",resume_from),
                            ("--route",route),("--live-graph",live_graph),("--live-queue",live_queue),
                            ("--native-positions",native_positions)):
            if value is not None:
                args.extend([flag,str(value)])
        for flag, enabled in (("--from-long",from_long),("--pyav",pyav),("--join-short-fit",join_short_fit),
                              ("--native-representatives",native_representatives)):
            if enabled:
                args.append(flag)
        return cls._launch(root, args, language, timeout, launcher)

    @classmethod
    def _launch(cls, root, args, language, timeout, launcher):
        require(type(timeout) in (int,float) and 0<timeout<=3600,"invalid stream timeout")
        cmd = ["bash",launcher or ROOT.parent/"start.sh","serve",*args,"--foreground"]
        proc = subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,start_new_session=True)
        try:
            if args[0] != "--reuse":
                event = _event(proc.stdout.readline())
                if event.get("event") == "tuning" and event.get("status") == "incomplete":
                    raise RuntimeError(f"{event['stage']} ({event['reason']}). {event['action']}")
                if (event.get("event")!="tuning" or event.get("status")!="selected"
                        or event.get("folder")!=str(root)):
                    raise RuntimeError(f"tuning did not select a service. Review {root/'report.json'}")
            ready = _event(proc.stdout.readline())
            if (ready.get("stage")!="ready" or ready.get("ready") is not True or ready.get("drained") is not False
                    or not ready.get("ports") or proc.poll() is not None):
                raise RuntimeError("foreground service did not become ready")
            client = cls(root, ready["ports"], timeout=timeout)
            client._run = ready.get("run_id" if client.native else "run")
            if (ready.get("model_id")!=client.model_id or not isinstance(client._run,str) or not client._run
                    or (client.native and ready.get("variant")!=client.variant)
                    or (not client.native and ready.get("direct_mode")!=client.direct_mode)):
                raise RuntimeError("foreground service differs from the selection")
            if client.native:
                client._owners[None] = client._run
            if language is not None:
                require(language in client.languages,"choose a registered language")
                client.language = language
            client.owns_service = True
            client._proc = proc
            client._finish = finalize(client,_stop,proc,os.getpid())
            return client
        except BaseException:
            _stop(proc,os.getpid())
            raise

    def _bind(self,port,info):
        if self.native:
            owner = info.get("run_id")
            reg = info.get("registration",{})
            valid = (info.get("state")=="ready" and info.get("model")==self.model_id
                     and info.get("route812")=="W_stage,D" and info.get("ports812")==list(self.ports)
                     and isinstance(reg,dict) and reg.get("native_ready") is True and reg.get("model_id")==self.model_id
                     and reg.get("profile")=="short144" and reg.get("route")==info.get("route812")
                     and isinstance(owner,str) and re.fullmatch("[A-Za-z0-9_.:-]{1,96}",owner))
        else:
            owner = info.get("pid")
            valid = (info.get("ready") is True and info.get("mode")=="eager" and info.get("lane")=="shared"
                     and info.get("max_samples")==64000 and set(info.get("languages",[]))==set(self.languages)
                     and type(owner) is int and owner>0)
        with self._lock:
            if self.closed:
                raise RuntimeError("client is closed")
            # Native shares one run. A general four-port service has two PIDs.
            if not valid or self._owners.setdefault(None if self.native else port,owner)!=owner:
                raise RecognitionError("unexpected listener, model or service owner")
        return owner

    def open(self,language=None):
        """Reserve a port and open one stream. This call sends no audio."""
        if language is None:
            language = self.language
        require(language in self.languages,"choose a registered language")
        with self._lock:
            if self.closed:
                raise RuntimeError("client is closed")
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError("foreground service exited")
            if len(self.ports) == 4:
                def load(port):
                    own = len(self._streams[port])
                    return own + len(self._streams[self._peer[port]]), own
                port = min(self._order, key=load)
                self._order.remove(port)
                self._order.append(port)
            else:
                port = min(self._order,key=lambda p:len(self._streams[p]))
                self._order.rotate(-1)
            stream = _Stream(self,port,language)
            self._streams[port].add(stream)
        try:
            stream._connect()
            return stream
        except BaseException:
            stream.close()
            raise

    def _release(self,stream):
        with self._lock:
            self._streams[stream.port].discard(stream)

    def close(self):
        with self._closing:
            with self._lock:
                self.closed = True
                streams = [s for group in self._streams.values() for s in group]
            for stream in streams:
                stream.close()
            if self._finish and (reply := self._finish()):
                code, raw = reply
                end = _event(raw)
                if (code or end.get("drained") is not True or end.get("stage")!="completed"
                        or end.get("ready") is not False or end.get("model_id")!=self.model_id
                        or end.get("run_id" if self.native else "run")!=self._run
                        or (end.get("service_exit")!=0 if self.native else end.get("state")!="stopped")):
                    raise RuntimeError("foreground service did not drain cleanly")
                self.exit = end
            return self.exit

    def __enter__(self):
        return self

    def __exit__(self,kind,error,trace):
        try:
            self.close()
        except RuntimeError as exc:
            if error is None:
                raise
            error.add_note(str(exc))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tuning_dir")
    parser.add_argument("recordings",nargs="+",type=Path,help="one to four seconds per recording")
    parser.add_argument("--ports",nargs="+",type=int,help="override local discovery with the current ports in order")
    parser.add_argument("--language")
    parser.add_argument("--codec",choices=("wav","pcma","pcmu","s16le","pcm16k"),default="wav")
    parser.add_argument("--timeout",type=float,default=30.)
    parser.add_argument("--show-text",action="store_true")
    args = parser.parse_args(argv)
    table = runpy.run_path(str(HERE/"voice_table.py"))
    phone = table["decoder"]()
    lock = threading.Lock()

    def emit(**fields):
        with lock:
            print(json.dumps(fields,ensure_ascii=False,allow_nan=False),flush=True)

    def one(job):
        index,path = job
        try:
            pcm,_,_ = table["audio"](path,args.codec,phone)
            require(32000<=len(pcm)<=128000,"expected one to four seconds")
            with client.open(args.language) as stream:
                # A quick two-request functional check, not a paced replay.
                cuts = [32000,len(pcm)] if len(pcm)>=64000 else [len(pcm)]
                pos = 0
                for end in cuts:
                    r = stream.feed(pcm[pos:end],final=end==len(pcm))
                    fields = dict(vars(r),token_count=len(r.tokens))
                    del fields["tokens"]
                    if not args.show_text:
                        del fields["text"]
                    emit(index=index,ok=True,**fields)
                    pos=end
            return True
        except (OSError,ValueError,TypeError,RuntimeError,http.client.HTTPException) as exc:
            data = getattr(exc,"partial",None)
            reason = data.get("error") if isinstance(data,dict) else None
            emit(index=index,ok=False,status=getattr(exc,"status",None),error=str(exc),
                 reason=reason if isinstance(reason,str) and re.fullmatch("[a-z0-9_]{1,96}",reason) else None)
            return False

    try:
        with StreamClient(args.tuning_dir,args.ports,timeout=args.timeout) as client, ThreadPoolExecutor() as workers:
            results = list(workers.map(one,enumerate(args.recordings,1)))
    except (ValueError,KeyError,TypeError,OSError,StopIteration) as exc:
        parser.error(str(exc))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
