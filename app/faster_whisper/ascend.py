"""Local 910B3 clients. These are extensions, not part of SYSTRAN's API."""
from __future__ import annotations
from dataclasses import dataclass
from http.client import HTTPConnection
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys
from threading import RLock
import uuid


class RecognitionError(RuntimeError):
    """The partial result, if any, is never a successful final result."""
    def __init__(self, message, *, status=None, partial=None):
        super().__init__(message)
        self.status=status
        self.partial=partial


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
    Call reset on cancellation. One instance per speaker/stream.
    """
    def __init__(self, port:int, language:str, timeout:float=30., *, use_draft:bool=True):
        if type(port) is not int or not 1<=port<=65535:
            raise ValueError('invalid loopback port')
        if language not in ('en','ha','ig','pcm','yo'):
            raise ValueError('unsupported short144 language')
        if not (0<timeout<=3600) or type(use_draft) is not bool:
            raise ValueError("invalid timeout or use_draft")
        self._client=HTTPConnection("127.0.0.1",port,timeout=timeout)
        self._lang=language
        self._port=port
        self._draft=use_draft
        self._gate=RLock()
        self._closed=False
        self.reset()

    def reset(self):
        with self._gate:
            self._pcm=b''
            self._tokens=()

    def close(self):
        with self._gate:
            self.reset()
            self._closed=True
            self._client.close()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()

    def feed(self, pcm16le:bytes, *, final:bool=False)->LiveResult:
        """Append 16 kHz mono signed 16-bit samples, max 4 s in total.
        A final empty chunk commits the accumulated prefix, without a draft.
        """
        with self._gate:
            if self._closed:
                raise RuntimeError('closed short144 session')
            try:
                if type(final) is not bool or not isinstance(pcm16le,(bytes,bytearray,memoryview)):
                    raise ValueError('supply PCM bytes and a boolean final flag')
                chunk=bytes(pcm16le)
                total=len(self._pcm)+len(chunk)
                if total%2 or total<2 or total>128000 or (not chunk and not final):
                    raise ValueError("invalid PCM16 length or more than four seconds in one utterance")
                pcm=self._pcm+chunk
                rid=uuid.uuid4().hex
                headers={"X-Request-Id":rid,"X-Language":self._lang,
                         "Content-Type":"application/octet-stream",
                         "X-Interim":"0" if final else "1"}
                if self._draft and self._tokens and chunk:
                    headers['X-Draft9']=','.join(str(t) for t in self._tokens[:12])
                self._client.request("POST","/v1/transcribe",pcm,headers)
                r=self._client.getresponse()
                body=r.read(1_048_577)
                if len(body)>1_048_576:
                    raise RecognitionError('oversized response',status=r.status)
                try:
                    v=json.loads(body)
                    if type(v) is not dict:raise ValueError()
                except (ValueError,UnicodeError) as exc:
                    raise RecognitionError('invalid server response',status=r.status) from exc
                if r.status!=200 or v.get('ok') is not True or v.get('eos') is not True or v.get('truncated') is not False:
                    raise RecognitionError("recognition failed",status=r.status,partial=v)
                tokens=v.get("tokens")
                if (v.get('request_id')!=rid or v.get('port773')!=self._port or
                    v.get('pcm_sha256')!=hashlib.sha256(pcm).hexdigest() or v.get('preview804') is not (not final)
                    or v.get('language')!=self._lang or type(tokens) is not list
                    or not all(type(t)is int and 0<=t<50257 for t in tokens)
                    or not isinstance(v.get('text'),str)):
                    raise RecognitionError('wrong endpoint, mismatched response or malformed tokens',status=r.status)
                result=LiveResult(rid,self._lang,v['text'],tuple(tokens),final,total//2,v['timing_ms'])
                if final:self.reset()
                else:self._pcm,self._tokens=pcm,result.tokens
                return result
            except Exception:
                self._client.close()
                self.reset()
                raise


def offline_orders(manifests, run, *, weights=None, model='naijavox', policy=None,
                   registered=None, expected_id=None, device='910B3', selection=None, selection_sha256=None):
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
    app=Path(__file__).resolve().parents[1]
    args=[sys.executable,'-Bu',str(app/'launcher.py'),'offline','--run',str(run)]
    if registered:
        if policy or model!='naijavox' or device not in ('910B3','cpu'):
            raise ValueError('use the registered engine without a public model policy')
        from model_registry import registration_path
        root=registration_path(registered,expected_id)
        args+=['--registered',str(root),'--expect-id',root.name,'--device',device]
        if selection is not None or selection_sha256 is not None:
            if not selection or not re.fullmatch('[a-f0-9]{64}',selection_sha256 or ''):
                raise ValueError('need a selected file and its trusted digest')
            args+=['--selection',str(Path(selection).resolve(strict=True)),'--selection-sha256',selection_sha256]
    else:
        if device!='910B3' or selection or selection_sha256 or expected_id or model not in ('naijavox','large-v3') or policy not in (None,'auto','fast'):
            raise ValueError('invalid performance profile')
        args+=['--model',model,'--weights',str(Path(weights).resolve(strict=True))]
        if policy:args+=['--offline-policy',policy]
    for p in paths:args+=['--manifest',p]
    subprocess.run(args,cwd=app,check=True)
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
