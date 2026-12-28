"""Local 910B3 clients. These are extensions, not part of SYSTRAN's API."""
from __future__ import annotations
from dataclasses import dataclass, field
from http.client import HTTPConnection as _HTTPConnection, HTTPException
from pathlib import Path
from functools import cache
import hashlib
import json
import re
import socket
import subprocess
import sys
from threading import RLock
from time import monotonic
import uuid


class _TimedSocket(socket.socket):
    """Keep one network budget across writes, headers and buffered body reads."""

    def _bound(self):
        left = self.deadline - monotonic()
        if left <= 0:
            raise TimeoutError("short request timed out")
        self.settimeout(left)

    def sendall(self, data, flags=0):
        self._bound()
        return super().sendall(data, flags)

    def recv_into(self, buffer, nbytes=0, flags=0):
        # HTTPResponse reads through socket.makefile(), which uses recv_into
        # even when HTTPConnection has detached a Connection: close reply.
        self._bound()
        received = super().recv_into(buffer, nbytes, flags)
        if monotonic() > self.deadline:
            raise TimeoutError("short request timed out")
        return received


class HTTPConnection(_HTTPConnection):
    """A numeric IPv4 loopback connection, without a timer thread per feed."""

    def request(self, *args, **kwargs):
        self.deadline = monotonic() + self.timeout
        if self.sock is not None:
            self.sock.deadline = self.deadline
        super().request(*args, **kwargs)

    def connect(self):
        sys.audit("http.client.connect", self, self.host, self.port)
        self.sock = _TimedSocket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.deadline = self.deadline
        self.sock._bound()
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.connect((self.host, self.port))


class RecognitionError(RuntimeError):
    """The partial result, if any, is never a successful final result."""
    def __init__(self, message, *, status=None, partial=None):
        super().__init__(message)
        self.status=status
        self.partial=partial


def _reply(connection):
    """The local services send exactly one bounded JSON object with a declared size."""
    from models.whisper.shape import decode
    with connection.getresponse() as response:
        lengths = response.headers.get_all("Content-Length", [])
        if (response.headers.get_all("Transfer-Encoding") or len(lengths) != 1
                or not re.fullmatch(r"[0-9]{1,7}", lengths[0])
                or response.length != int(lengths[0]) or response.length > 1_048_576):
            raise RecognitionError("invalid response framing or size", status=response.status)
        size = response.length
        body = response.read(size)
        if len(body) != size:
            raise RecognitionError("incomplete response", status=response.status)
    try:
        value = decode(body)
        if type(value) is not dict:
            raise ValueError()
    except (ValueError, OverflowError, RecursionError):
        raise RecognitionError("invalid server response", status=response.status) from None
    return response.status, value


@dataclass(frozen=True)
class Recognition:
    """One verified final response. Keep customer text and tokens out of repr()."""
    request_id: str
    model_id: str
    mode: str
    language: str
    samples: int
    text: str = field(repr=False)
    tokens: tuple[int, ...] = field(repr=False)
    timing_ms: dict = field(repr=False)


def _service_options(port, timeout, expected_id):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("invalid loopback port")
    if type(timeout) not in (int, float) or not 0 < timeout <= 3600:
        raise ValueError("invalid request timeout")
    if not isinstance(expected_id, str) or not re.fullmatch(r"(?:wsp|lv3)-[a-f0-9]{64}", expected_id):
        raise ValueError("expected a full registered Whisper ID")


@cache
def _order_client_type():
    # Both the Direct tools and the SDK use this exact client. Resolve its
    # checked path explicitly, independent of any top-level tools package.
    from runpy import run_path
    client = Path(__file__).resolve().parents[1] / "tools" / "resident_whisper.py"
    return run_path(str(client))["ResidentWhisper"]


def open_order_client(*, port, expected_id, timeout=600, language=None):
    """Attach to the local Direct file API. Never launch a process from SDK metadata."""
    _service_options(port, timeout, expected_id)
    return _order_client_type()(port=port, expected_id=expected_id, timeout=timeout, language=language,
                                require_resident=True)


@dataclass(frozen=True, kw_only=True)
class TranscriptionClient:
    """Complete utterances on a trusted local general Whisper service.

    Each caller owns its socket. No connection or credential is shared and no
    ambiguous network failure is automatically resubmitted.
    """
    port: int
    expected_id: str
    timeout: float = 40.0

    def __post_init__(self):
        _service_options(self.port, self.timeout, self.expected_id)

    def transcribe(self, pcm16le: bytes, *, language: str) -> Recognition:
        """Send 1 to 480,000 signed 16 kHz mono PCM samples without a WAV header."""
        from models.whisper.shape import DECODER_BUDGET
        if not isinstance(language, str) or not re.fullmatch("[a-z]{2,3}", language):
            raise ValueError("invalid language")
        if (not isinstance(pcm16le, bytes) or not 0 < len(pcm16le) <= 960_000 or len(pcm16le) % 2
                or (pcm16le.startswith((b"RIFF", b"RF64")) and pcm16le[8:12] == b"WAVE")):
            raise ValueError("expected raw 16 kHz PCM16LE mono, up to 30 seconds")
        rid = uuid.uuid4().hex
        headers = {"Content-Type": "application/octet-stream", "X-Language": language,
                   "X-Request-Id": rid, "X-Model-Id": self.expected_id, "Connection": "close"}
        connection = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            connection.request("POST", "/v1/transcribe", pcm16le, headers)
            status, row = _reply(connection)
        except (OSError, HTTPException):
            raise RecognitionError("no confirmed recognition response") from None
        finally:
            connection.close()
        if status != 200 or row.get("ok") is not True:
            raise RecognitionError("recognition failed", status=status)
        if (row.get("request_id") != rid or row.get("model_id") != self.expected_id
                or row.get("language") != language or row.get("pcm_sha256") != hashlib.sha256(pcm16le).hexdigest()):
            raise RecognitionError("response identity mismatch", status=status)
        tokens, text = row.get("tokens"), row.get("text")
        if (row.get("eos") is not True or row.get("error") is not None or row.get("truncated", False) is not False
                or "preview804" in row or row.get("possible_cap") or row.get("fallback")
                or not isinstance(row.get("mode"), str) or not row["mode"].strip()
                or not isinstance(text, str) or not isinstance(tokens, list) or len(tokens) > DECODER_BUDGET
                or any(type(t) is not int or t < 0 for t in tokens) or not isinstance(row.get("timing_ms"), dict)):
            raise RecognitionError("incomplete or invalid final response", status=status)
        return Recognition(rid, self.expected_id, row["mode"], language, len(pcm16le) // 2,
                           text, tuple(tokens), row["timing_ms"])


@dataclass(frozen=True)
class LiveResult:
    request_id:str
    language:str
    text:str
    tokens:tuple[int,...]
    final:bool
    samples:int
    timing_ms:dict


class ShortSession:
    """One in-flight short144 utterance at a time. feed takes *new* PCM only.

    The server always receives the accumulated waveform. On a failure, the
    retained waveform is cleared and the exception carries no successful result.
    Use one instance per speaker. reset() can cancel a blocked feed from another
    thread. A session stays on its selected model across utterances.
    timeout limits the network operations of one feed, including response
    headers and body. It excludes waiting for another feed on this instance.
    """
    def __init__(self, port:int, language:str, timeout:float=30., *, use_draft:bool=True,
                 expected_id=None):
        if type(port) is not int or not 1<=port<=65535:
            raise ValueError("invalid loopback port")
        if not isinstance(language,str) or not re.fullmatch("[a-z]{2,3}",language):
            raise ValueError("unsupported short144 language")
        if expected_id is not None and not self._model_name(expected_id):
            raise ValueError("invalid expected model ID")
        if type(timeout) not in (int,float) or not (0<timeout<=3600) or type(use_draft) is not bool:
            raise ValueError("invalid timeout or use_draft")
        self._expected_id=expected_id
        self._client=HTTPConnection("127.0.0.1",port,timeout=timeout)
        self._lang=language
        self._port=port
        self._draft=use_draft
        # Serialize feeds, but never hold the state lock during socket I/O.
        self._gate=RLock()
        self._state=RLock()
        self._closed=False
        self._sending=False
        self._reading=None
        self._cancelled=False
        self._clear()

    @staticmethod
    def _model_name(value):
        return isinstance(value,str) and (value=="naijavox" or re.fullmatch("lv3-[a-f0-9]{64}",value) is not None)

    @property
    def model_id(self):
        """Explicit pin, or the model on the first successful response."""
        with self._state:
            return self._expected_id

    def _clear(self):
        self._pcm=b""
        self._tokens=()
        self._run_id=None

    def reset(self):
        """Discard this utterance. An in-flight feed will raise RecognitionError.

        Cancellation is local. An already reserved device row is still owned by
        the server until completion, and is never reused by this client.
        """
        with self._state:
            self._clear()
            if self._sending:
                self._cancelled=True
                # getresponse() can detach the socket after parsing the
                # headers while a file object still owns the response body.
                sock=self._reading if self._reading is not None else self._client.sock
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

    def close(self):
        with self._state:
            self._closed=True
            self.reset()
        with self._gate:
            self._client.close()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()

    def _response(self, rid, pcm, final, draft, run):
        from models.whisper.draft import reply_tokens
        status,v=_reply(self._client)
        if status!=200 or v.get("ok") is not True:
            raise RecognitionError("recognition failed",status=status,partial=v)
        model=v.get("model_id")
        owner=v.get("run_id")
        if (not self._model_name(model) or (self._expected_id and model!=self._expected_id)
                or (run is not None and owner!=run)
                or (owner is not None and (not isinstance(owner,str) or
                    not re.fullmatch("[A-Za-z0-9_.:-]{1,96}",owner)))):
            raise RecognitionError("unexpected model or service identity",status=status)
        try:
            tokens=reply_tokens(v,rid,self._port,self._lang,hashlib.sha256(pcm).hexdigest(),
                                final,draft,samples=len(pcm)//2)
        except ValueError as exc:
            raise RecognitionError(str(exc),status=status) from exc
        if not isinstance(v.get("timing_ms"),dict):
            raise RecognitionError("missing service timing",status=status)
        return LiveResult(rid,self._lang,v["text"],tuple(tokens),final,len(pcm)//2,v["timing_ms"]), model, owner

    def feed(self, pcm16le:bytes, *, final:bool=False)->LiveResult:
        """Append 16 kHz mono signed 16-bit samples, max 4 s in total.
        A final empty chunk commits the accumulated prefix, without a draft.
        """
        with self._gate:
            with self._state:
                if self._closed:
                    raise RuntimeError("closed short144 session")
                self._sending=True
                self._cancelled=False
                prefix,tokens,run=self._pcm,self._tokens,self._run_id
            try:
                if type(final) is not bool or not isinstance(pcm16le,(bytes,bytearray,memoryview)):
                    raise ValueError("supply PCM bytes and a boolean final flag")
                chunk=bytes(pcm16le)
                total=len(prefix)+len(chunk)
                if total%2 or total<2 or total>128000 or (not chunk and not final):
                    raise ValueError("invalid PCM16 length or more than four seconds in one utterance")
                pcm=prefix+chunk
                rid=uuid.uuid4().hex
                headers={"X-Request-Id":rid,"X-Language":self._lang,
                         "Content-Type":"application/octet-stream",
                         "X-Interim":"0" if final else "1"}
                if self._expected_id:
                    headers["X-Model-Id"]=self._expected_id
                if run is not None:
                    headers["X-Run-Id"]=run
                draft=tokens[:12] if self._draft and chunk else ()
                if draft:
                    headers["X-Draft9"]=",".join(map(str,draft))
                with self._state:
                    if self._cancelled:
                        raise RecognitionError("utterance cancelled")
                self._client.request("POST","/v1/transcribe",pcm,headers)
                with self._state:
                    self._reading=self._client.sock
                    if self._cancelled:
                        raise RecognitionError("utterance cancelled")
                result,model,owner=self._response(rid,pcm,final,draft,run)
                with self._state:
                    if self._cancelled:
                        raise RecognitionError("utterance cancelled")
                    self._expected_id=model
                    self._sending=False
                    self._reading=None
                    if final:
                        self._clear()
                    else:
                        self._pcm,self._tokens,self._run_id=pcm,result.tokens,owner
                    return result
            except BaseException as exc:
                with self._state:
                    self._sending=False
                    self._reading=None
                    self._clear()
                    cancelled=self._cancelled
                try:
                    self._client.close()
                except OSError as cleanup:
                    # The failed call must never donate its prefix to the next
                    # utterance or hide the actual protocol/recognition error.
                    exc.add_note(f"HTTP close failed ({type(cleanup).__name__})")
                if cancelled and isinstance(exc,Exception):
                    raise RecognitionError("utterance cancelled") from exc
                raise


def offline_orders(manifests, run, *, weights=None, model='naijavox', policy=None,
                   registered=None, expected_id=None, device='910B3', selection=None, selection_sha256=None,
                   calibration=None):
    """Consume an ordered sequence of JSONL manifests, one resident process.
    Returns the ordered result paths. Run on an idle card, with no other model owner.
    A failed order raises and leaves diagnostic evidence in run.
    """
    if isinstance(manifests,(str,Path)):
        manifests=[manifests]
    paths=[str(Path(p).resolve(strict=True)) for p in manifests]
    if not paths or bool(weights)==bool(registered):
        raise ValueError('provide manifests and exactly one model source')
    run=Path(run).resolve()
    if run.exists():raise FileExistsError(run)
    from .whisper import runtime_path
    app = runtime_path()
    args=[sys.executable,'-Bu',str(app/'launcher.py'),'offline','--run',str(run)]
    if registered:
        if policy not in (None,'auto','fast','general') or model!='naijavox' or device not in ('910B3','cpu'):
            raise ValueError('invalid registered offline policy')
        if policy=='fast' and not calibration:
            raise ValueError('registered fast requires calibration')
        if calibration and (selection or selection_sha256 or policy=='general'):
            raise ValueError('do not mix general selection and fast calibration')
        from model_registry import registration_path
        root=registration_path(registered,expected_id)
        args+=['--registered',str(root),'--expect-id',root.name,'--device',device]
        if policy:args+=['--offline-policy',policy]
        if calibration:args+=['--calibration',str(Path(calibration).resolve(strict=True))]
        if selection is not None or selection_sha256 is not None:
            if not selection or not re.fullmatch('[a-f0-9]{64}',selection_sha256 or ''):
                raise ValueError('need a selected file and its trusted digest')
            args+=['--selection',str(Path(selection).resolve(strict=True)),'--selection-sha256',selection_sha256]
    else:
        if calibration or device!='910B3' or selection or selection_sha256 or expected_id or model not in ('naijavox','large-v3') or policy not in (None,'auto','fast'):
            raise ValueError('invalid performance profile')
        args+=['--model',model,'--weights',str(Path(weights).resolve(strict=True))]
        if policy:args+=['--offline-policy',policy]
    for p in paths:args+=['--manifest',p]
    subprocess.run(args,cwd=app,check=True)
    if registered:
        summary=json.loads((run/'summary.json').read_bytes())
        if (summary.get('model')!=root.name or summary.get('stopped_cleanly') is not True or
                len(summary.get('orders',()))!=len(paths)):
            raise RecognitionError('offline process or registered model mismatch')
        if policy=='fast':
            ready=json.loads((run/'performance-ready.json').read_bytes())
            if (ready.get('model_id')!=root.name or ready.get('profile')!='fast' or
                    ready.get('route')!='DHI' or ready.get('native_ready') is not True or
                    not ready.get('calibration_key') or
                    ready['calibration_key']!=summary.get('calibration_key')):
                raise RecognitionError('missing verified DHI owner')
    outputs=[]
    for i,path in enumerate(paths):
        target=run/'outputs'/f'{i:03d}.jsonl'
        with Path(path).open('rb') as src, target.open('rb') as replies:
            for j,(item,line) in enumerate(zip(src,replies,strict=True)):
                a,b=json.loads(item),json.loads(line)
                if (b.get('index')!=j or b.get('request_id')!=a['request_id'] or b.get('language')!=a['language']
                    or b.get('ok') is not True or b.get('eos') is not True or not b.get('text','').strip()):
                    raise RecognitionError("offline row failed checks")
        outputs.append(target)
    return outputs
